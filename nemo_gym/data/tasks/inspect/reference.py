# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse ``inspect:`` task references."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


REF_PREFIX = "inspect:"
# The block of run settings on the command line: ``+inspect.<setting>=<value>``.
SETTINGS_KEY = "inspect"
# Where the run keeps the rows and run config it prepares, as a setting of that block. A submitted run sets it to a
# folder in its job directory, so a continuation in a fresh checkout finds the same rows.
OUTPUT_ROOT_KEY = f"{SETTINGS_KEY}.output_root"

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PACKAGE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")


class InspectTargetError(ValueError):
    """An ``inspect:`` reference or its settings cannot be used; the message says what to change."""


def is_inspect_ref(target: str) -> bool:
    return target.startswith(REF_PREFIX)


@dataclass(frozen=True)
class InspectTaskRef:
    """One Inspect task: registered by an installed package, or defined in a Python file."""

    kind: Literal["package", "file"]
    name: str
    package: str | None = None
    file: str | None = None

    @property
    def reference(self) -> str:
        """The reference as rows record it; a task file is named by its absolute path."""
        if self.kind == "package":
            return f"{REF_PREFIX}{self.package}/{self.name}"
        return f"{REF_PREFIX}{self.file}@{self.name}"

    def spec(self, task_args: dict[str, Any] | None = None) -> dict[str, Any]:
        """What an Inspect worker needs to load the task."""
        return {
            "kind": self.kind,
            "name": self.name,
            "package": self.package,
            "file": self.file,
            "task_args": dict(task_args or {}),
        }

    def taskset(self, task_args: dict[str, Any] | None = None) -> str:
        """The taskset name of this task's rows. Task arguments select the samples, so they are part of it."""
        source = self.package if self.kind == "package" else Path(self.file or "").stem
        name = f"inspect:{source}/{self.name}"
        if task_args:
            canonical = json.dumps(task_args, sort_keys=True, separators=(",", ":"), default=str)
            name += f"#{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:8]}"
        return name


def parse_ref(target: str) -> InspectTaskRef:
    """Parse ``inspect:<package>/<task>`` or ``inspect:<file.py>@<task>``."""
    if not is_inspect_ref(target):
        raise InspectTargetError(
            f"Not an Inspect task reference: {target!r} (expected `{REF_PREFIX}<package>/<task>`)"
        )
    rest = target[len(REF_PREFIX) :]
    file_part, at, task_name = rest.rpartition("@")
    if at and file_part.endswith(".py"):
        if not _NAME.fullmatch(task_name):
            raise InspectTargetError(f"{target!r}: {task_name!r} is not a task name")
        path = Path(file_part).expanduser().resolve()
        if not path.is_file():
            raise InspectTargetError(f"{target!r}: no task file at {path}")
        return InspectTaskRef(kind="file", name=task_name, file=str(path))
    package, slash, task_name = rest.partition("/")
    if not slash or not _PACKAGE.fullmatch(package) or not _NAME.fullmatch(task_name):
        raise InspectTargetError(
            f"{target!r} is not an Inspect task reference; expected `{REF_PREFIX}<package>/<task>` "
            f"(for example `{REF_PREFIX}inspect_evals/bbq`) or `{REF_PREFIX}<file.py>@<task>`"
        )
    return InspectTaskRef(kind="package", name=task_name, package=package)
