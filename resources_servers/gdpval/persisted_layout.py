# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where persisted deliverables live: ``<root>/task_<task_id>/repeat_<n>/``.

``<n>`` is the rollout index of one of Gym's own rollouts, or ``id_<rollout_id>`` for a rollout another
orchestrator named (see ``repeat_key_from_rollout_id``). /verify writes this layout; the comparison scorer, multistage reuse and the transport assignment read it,
including reference trees from earlier runs. ``finish_params.json`` in a repeat directory marks a finished run.
"""

import re
import stat
from pathlib import Path
from typing import Union


FINISH_PARAMS_FILE = "finish_params.json"
_ROLLOUT_ID = re.compile(r"(\d+)-(\d+)")


def default_root(output: str | Path | None) -> Path:
    """Keep deliverables beside this run's rollouts. Standalone servers must supply a directory."""
    if not output:
        raise ValueError("Set persist_deliverables_dir when running GDPVal without output_jsonl_fpath")
    path = Path(output).absolute()
    return path.parent / "gdpval" / path.name / "deliverables_cache"


def task_dir(root: Union[str, Path], task_id: str) -> Path:
    return Path(root) / f"task_{task_id}"


def repeat_dir(root: Union[str, Path], task_id: str, repeat: Union[int, str]) -> Path:
    return task_dir(root, task_id) / f"repeat_{repeat}"


def repeat_key_from_rollout_id(rollout_id: str) -> str:
    """Name a rollout's repeat directory after its rollout id.

    Gym derives its own rollout ids as ``"<task_index>-<rollout_index>"``; their key is the rollout index, so a task's
    repeats are ``repeat_0``, ``repeat_1``, ... An id that another orchestrator assigns, such as
    ``trial-<trial_id>-attempt-<n>``, keeps the whole id under an ``id_`` prefix, so each such rollout still gets a
    directory of its own and none can share one with a Gym repeat: ``"0"`` keys ``id_0``, not ``0`` like ``"7-0"``.
    ``EpisodeId`` allows only path-safe characters in a rollout id.
    """
    match = _ROLLOUT_ID.fullmatch(rollout_id)
    return str(int(match.group(2))) if match else f"id_{rollout_id}"


def file_mode(path: Path) -> int:
    """Return zero for a missing path and propagate storage errors that Path.is_dir() or is_file() can hide."""
    try:
        return path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0


def repeat_dirs(task_dir: Path, *, raise_storage_errors: bool = False) -> list[Path]:
    """All deliverable dirs of a task, supporting both layouts.

    New: ``task_<id>/repeat_<n>/`` — return every repeat dir, sorted. Old: flat ``task_<id>/`` — return
    ``[task_dir]``. Missing → ``[]``.
    """

    def is_directory(path: Path) -> bool:
        return stat.S_ISDIR(file_mode(path)) if raise_storage_errors else path.is_dir()

    if not is_directory(task_dir):
        return []
    repeats = sorted(p for p in task_dir.iterdir() if p.name.startswith("repeat_") and is_directory(p))
    return repeats or [task_dir]
