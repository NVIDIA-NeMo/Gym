# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The operator's Toolathlon checkout: the tasks, the harness code and the account set a run uses.

Gym ships none of Toolathlon. The operator clones https://github.com/hkust-nlp/Toolathlon at
``PINNED_COMMIT`` and fills in ``configs/`` as its README describes (API keys, OAuth tokens, service-account
files). That folder is one account set: every rollout of a run copies it into its task container, so two
runs that point at the same checkout share the same external accounts.
"""

import subprocess
import tarfile
from pathlib import Path


PINNED_COMMIT = "9be8d8fe07a497b18ee61e3f2ae694e9797f39eb"  # pragma: allowlist secret (public commit)
TASK_COLLECTION = "finalpool"
# What the checkout's own runner copies into a task container (scripts/run_single_decoupled.sh).
PROJECT_PATHS = (
    "configs",
    "deployment/k8s",
    "scripts",
    "deployment/canvas/logs",
    "global_preparation/check_installation.py",
    "local_binary/github-mcp-server",
    "utils",
    "main.py",
)
REQUIRED_PATHS = (
    "configs/token_key_session.py",
    "configs/global_configs.py",
    "configs/mcp_servers",
    "scripts",
    "utils",
)
# Rotating OAuth state that the runner bind-mounts instead of copying, and interpreter caches.
EXCLUDED_NAMES = frozenset({".mcp-auth", "__pycache__"})


class CheckoutError(ValueError):
    """The configured folder is not a usable Toolathlon checkout."""


def _keep(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if EXCLUDED_NAMES & set(Path(member.name).parts) else member


class ToolathlonCheckout:
    """Read the tasks and pack the files of one Toolathlon checkout."""

    def __init__(self, root: str | Path, *, require_pinned_commit: bool = True) -> None:
        self.root = Path(root).expanduser().resolve()
        missing = [path for path in REQUIRED_PATHS if not (self.root / path).exists()]
        if missing:
            raise CheckoutError(
                f"{self.root} is not a configured Toolathlon checkout: it has no {', '.join(missing)}. Clone "
                f"https://github.com/hkust-nlp/Toolathlon at {PINNED_COMMIT} and fill in configs/ as its README says"
            )
        self.commit = self._head_commit()
        if require_pinned_commit and self.commit != PINNED_COMMIT:
            raise CheckoutError(
                f"{self.root} is at commit {self.commit or 'unknown'}, not the pinned {PINNED_COMMIT}; check that "
                "commit out, or set require_pinned_commit: false to run another one (its scores are not comparable)"
            )

    def _head_commit(self) -> str | None:
        result = subprocess.run(
            ["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        return result.stdout.strip() or None if result.returncode == 0 else None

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
        target.touch(mode=0o600)
        with tarfile.open(target, "w") as archive:
            for relative in PROJECT_PATHS:
                if (self.root / relative).exists():
                    archive.add(self.root / relative, arcname=relative, filter=_keep)
        return target

    def pack_task(self, task: str, target: Path) -> Path:
        target.touch(mode=0o600)
        with tarfile.open(target, "w") as archive:
            archive.add(self.task_dir(task), arcname=f"tasks/{TASK_COLLECTION}/{task}", filter=_keep)
        return target
