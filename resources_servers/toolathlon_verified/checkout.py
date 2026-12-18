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
"""The Toolathlon checkout a run uses: the tasks, the harness code and the account set.

Gym ships none of Toolathlon. It clones https://github.com/hkust-nlp/Toolathlon at ``PINNED_COMMIT`` on first
use, or reads a checkout the operator names. The account set is the operator's: the files the Toolathlon README
has them create in ``configs/`` (API keys, OAuth tokens, service-account files), kept in a folder of their own
or in the ``configs/`` of their checkout. Every rollout of a run copies it into its task container, so two runs
that use the same account set share the same external accounts.
"""

import platform
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


UPSTREAM_URL = "https://github.com/hkust-nlp/Toolathlon.git"
PINNED_COMMIT = "0a14f4ef43e77f9611ad95bcd88dc5df6fc15c34"  # pragma: allowlist secret (public commit)
DEFAULT_CACHE_DIR = Path(__file__).parent / ".toolathlon"
TASK_COLLECTION = "finalpool"
GITHUB_MCP_SERVER = "local_binary/github-mcp-server"
# What the checkout's own runner copies into a task container (scripts/run_single_decoupled.sh).
PROJECT_PATHS = (
    "configs",
    "deployment/k8s",
    "scripts",
    "deployment/canvas/logs",
    "global_preparation/check_installation.py",
    GITHUB_MCP_SERVER,
    "utils",
    "main.py",
)
HARNESS_PATHS = ("configs/mcp_servers", "scripts", "utils")
# The harness code the evaluation runs and imports. It holds no credential.
CODE_PATHS = ("scripts", "utils", "main.py")
# The files of the account set that every task needs. Upstream ships only examples of them.
ACCOUNT_SET_FILES = ("token_key_session.py", "global_configs.py")
# Rotating OAuth state that the runner bind-mounts instead of copying, and interpreter caches.
EXCLUDED_NAMES = frozenset({".mcp-auth", "__pycache__"})


class CheckoutError(ValueError):
    """The configured folders are not a usable Toolathlon checkout and account set."""


def _keep(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if EXCLUDED_NAMES & set(Path(member.name).parts) else member


def clone_pinned_commit(cache_dir: str | Path | None = None) -> Path:
    """The upstream repository at ``PINNED_COMMIT``, cloned into ``cache_dir`` (``DEFAULT_CACHE_DIR``) on first use.

    The clone is built beside its final folder and renamed into place, so a process never reads a partial
    clone and two processes that start together both end with a complete one.
    """
    cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR).expanduser().resolve()
    target = cache_dir / PINNED_COMMIT
    if target.is_dir():
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{PINNED_COMMIT[:12]}-", dir=cache_dir))
    try:
        for arguments in (
            ["init", "-q"],
            ["remote", "add", "origin", UPSTREAM_URL],
            ["fetch", "-q", "--depth", "1", "origin", PINNED_COMMIT],
            ["checkout", "-q", "--detach", "FETCH_HEAD"],
        ):
            result = subprocess.run(
                ["git", "-C", str(staging), *arguments], capture_output=True, text=True, errors="replace", check=False
            )
            if result.returncode != 0:
                raise CheckoutError(
                    f"could not clone {UPSTREAM_URL} at {PINNED_COMMIT} into {cache_dir}: git {arguments[0]} failed: "
                    f"{result.stderr.strip()[-500:]}. Clone it yourself and set toolathlon_checkout to the folder"
                )
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir():  # otherwise another process finished the same clone first
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def head_commit(root: str | Path) -> str | None:
    """The commit a checkout is at, or nothing when the folder is not a git checkout."""
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return result.stdout.strip() or None if result.returncode == 0 else None


def binary_for_this_machine(binaries: dict[str, str]) -> Path | None:
    """The file ``binaries`` names for this host's machine architecture (``platform.machine()``), if any."""
    path = binaries.get(platform.machine())
    return Path(path).expanduser().resolve() if path else None


class ToolathlonCheckout:
    """Read the tasks and pack the files of one Toolathlon checkout and one account set.

    ``root`` is the operator's checkout, or nothing to use the clone of the pinned commit. ``account_set`` is
    a folder whose files go into the container's ``configs/``, over those of the checkout; without it the
    checkout's own ``configs/`` is the account set. ``github_mcp_server`` replaces the GitHub MCP server binary
    of the checkout, which upstream ships for x86_64 only.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        account_set: str | Path | None = None,
        github_mcp_server: str | Path | None = None,
        require_pinned_commit: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve() if root else clone_pinned_commit()
        self.account_set = Path(account_set).expanduser().resolve() if account_set else None
        self.github_mcp_server = Path(github_mcp_server).expanduser().resolve() if github_mcp_server else None
        missing = [path for path in HARNESS_PATHS if not (self.root / path).exists()]
        if missing:
            raise CheckoutError(
                f"{self.root} is not a Toolathlon checkout: it has no {', '.join(missing)}. Clone {UPSTREAM_URL} "
                f"at {PINNED_COMMIT}, or leave toolathlon_checkout unset to have Gym clone it"
            )
        account_dir = self.account_set or self.root / "configs"
        missing = [name for name in ACCOUNT_SET_FILES if not (account_dir / name).is_file()]
        if missing:
            raise CheckoutError(
                f"{account_dir} is not a Toolathlon account set: it has no {', '.join(missing)}. Create the files "
                "the Toolathlon README describes for configs/ there"
                + ("" if self.account_set or root else " and set toolathlon_account_set to the folder")
            )
        if self.github_mcp_server and not self.github_mcp_server.is_file():
            raise CheckoutError(f"the GitHub MCP server binary {self.github_mcp_server} does not exist")
        self.commit = head_commit(self.root)
        if require_pinned_commit and self.commit != PINNED_COMMIT:
            raise CheckoutError(
                f"{self.root} is at commit {self.commit or 'unknown'}, not the pinned {PINNED_COMMIT}; check that "
                "commit out, or set require_pinned_commit: false to run another one (its scores are not comparable)"
            )

    def task_dir(self, task: str) -> Path:
        """The folder of one task, refusing a name that is not a single folder of the task collection."""
        path = self.root / "tasks" / TASK_COLLECTION / task
        if Path(task).name != task or not (path / "task_config.json").is_file():
            raise CheckoutError(f"{self.root} has no task {task!r} in tasks/{TASK_COLLECTION}")
        return path

    def task_names(self) -> list[str]:
        collection = self.root / "tasks" / TASK_COLLECTION
        return sorted(path.parent.name for path in collection.glob("*/task_config.json"))

    def pack_project(self, target: Path) -> Path:
        """Write the harness code and the account set to one archive, readable only by this user."""

        def keep_harness(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
            return None if self.github_mcp_server and member.name == GITHUB_MCP_SERVER else _keep(member)

        def executable(member: tarfile.TarInfo) -> tarfile.TarInfo:
            member.mode = 0o755
            return member

        target.touch(mode=0o600)
        with tarfile.open(target, "w") as archive:
            for relative in PROJECT_PATHS:
                if (self.root / relative).exists():
                    archive.add(self.root / relative, arcname=relative, filter=keep_harness)
            # Extraction keeps the last entry of a name, so these replace the checkout's files.
            if self.account_set:
                archive.add(self.account_set, arcname="configs", filter=_keep)
            if self.github_mcp_server:
                archive.add(self.github_mcp_server, arcname=GITHUB_MCP_SERVER, filter=executable)
        return target

    def pack_code(self, target: Path) -> Path:
        """Write the harness code alone to one archive."""
        target.touch(mode=0o600)
        with tarfile.open(target, "w") as archive:
            for relative in CODE_PATHS:
                if (self.root / relative).exists():
                    archive.add(self.root / relative, arcname=relative, filter=_keep)
        return target

    def pack_task(self, task: str, target: Path) -> Path:
        target.touch(mode=0o600)
        with tarfile.open(target, "w") as archive:
            archive.add(self.task_dir(task), arcname=f"tasks/{TASK_COLLECTION}/{task}", filter=_keep)
        return target
