# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse ``inspect:`` task references."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


REF_PREFIX = "inspect:"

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
        """The reference as a command names it; a task file is named by its absolute path."""
        if self.kind == "package":
            return f"{REF_PREFIX}{self.package}/{self.name}"
        return f"{REF_PREFIX}{self.file}@{self.name}"

    @property
    def file_key(self) -> str | None:
        """What names a task file wherever it is: its file name and a digest of its content, ``quiz@1a2b3c4d``.

        ``None`` for a task of a package. Raises ``OSError`` when the file cannot be read.
        """
        if self.kind == "package":
            return None
        path = Path(self.file or "")
        return f"{path.stem}@{hashlib.sha256(path.read_bytes()).hexdigest()[:8]}"

    @property
    def row_reference(self) -> str:
        """The reference as rows record it. A task file is named by ``file_key``, not by where it is
        (``inspect:quiz@1a2b3c4d/quiz``), so the rows of one file are the same rows in every folder; the run
        config lists the run's task files (``source_file_path``). Raises ``OSError`` when the file cannot be read."""
        if self.kind == "package":
            return self.reference
        return f"{REF_PREFIX}{self.file_key}/{self.name}"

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
        """The taskset name of this task's rows. Task arguments select the samples, so they are part of it.

        A task file is named by its file name and a digest of its content: ``inspect:quiz@1a2b3c4d/quiz``. Files
        of the same name with different content are different tasksets, and one file is the same taskset wherever
        it is, so a run continued from another checkout finds its rows. An edited file is another taskset. No
        package name holds ``@``. Raises ``OSError`` when the file cannot be read.
        """
        return row_taskset(self.row_reference, task_args)


def row_taskset(row_reference: str, task_args: Mapping[str, Any] | None = None) -> str:
    """The taskset of rows that record ``row_reference`` and ``task_args``."""
    if not task_args:
        return row_reference
    return f"{row_reference}#{_digest(json.dumps(task_args, sort_keys=True, separators=(',', ':'), default=str))}"


_FILE_ROW_REFERENCE = re.compile(rf"{REF_PREFIX}(?P<key>[^/]+@[0-9a-f]{{8}})/(?P<name>[A-Za-z_][A-Za-z0-9_]*)")


def resolve_row_reference(task: str, source_file_path: Sequence[str]) -> InspectTaskRef:
    """The task a row's reference names. ``source_file_path`` lists the run's task files; a row names one of
    them by its ``file_key``, so the files are read to find it.

    Raises ``InspectTargetError`` when a row names a task file that is not among them: none was given, or the
    file there is not the one the rows were prepared from.
    """
    named = _FILE_ROW_REFERENCE.fullmatch(task)
    if named is None:
        # A task of a package, or a row that names its task file by path.
        return parse_ref(task)
    seen = []
    for path in source_file_path:
        ref = InspectTaskRef(kind="file", name=named["name"], file=str(path))
        try:
            found = ref.file_key
        except OSError as error:
            seen.append(f"{path} cannot be read ({error})")
            continue
        if found == named["key"]:
            return ref
        seen.append(f"{path} is {found!r}")
    if not seen:
        raise InspectTargetError(
            f"{task!r} names a task file by its content, and the run's `source_file_path` setting lists no file. "
            f"Start the run with `gym eval run inspect:<file.py>@{named['name']}`, which writes it."
        )
    raise InspectTargetError(
        f"{task!r}: the task file of this run is not the file the rows were prepared from ({'; '.join(seen)}). "
        "Run the command again from the file as it is now; an edited or renamed file is another task."
    )


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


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
