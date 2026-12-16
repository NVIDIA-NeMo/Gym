# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the Incident Arena tasks into the `incident_arena` dataset entry for Gym's `harbor` environment server.

Incident Arena publishes its 20 tasks as Harbor task folders, so this script copies them unchanged from the pinned
commit of the upstream repository into `environments/harbor/incident_arena/` (gitignored there). Task folder names
end in a content hash, so they also pin the task versions the public leaderboard scored. Run it with
`python -m benchmarks.incident_arena.prepare_harbor_env`.

Evaluation only: never train or select on these tasks.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path


REPO_URL = "https://github.com/abundant-ai/incident-arena.git"
# The repository's main branch on 2026-12-16 (committed 2026-09-30): the 20 tasks of the leaderboard.
REVISION = "fba011e451653c4058c2dc80a97c5d260c036872"  # pragma: allowlist secret (a git commit, not a credential)
EXPECTED_TASKS = 20
ENTRY_DIR = Path(__file__).resolve().parents[2] / "environments" / "harbor" / "incident_arena"


def write_entry(tasks_dir: Path, entry_dir: Path) -> list[str]:
    """Copy every task folder (one with a ``task.toml``) under ``tasks_dir`` into ``entry_dir``, replacing an
    earlier copy of the same task, and return the task names. Refuses a tree without exactly 20 tasks."""
    tasks = sorted(path for path in tasks_dir.iterdir() if (path / "task.toml").is_file())
    if len(tasks) != EXPECTED_TASKS:
        raise RuntimeError(
            f"Expected {EXPECTED_TASKS} task folders with a task.toml in {tasks_dir}, found {len(tasks)}"
        )
    for task in tasks:
        target = entry_dir / task.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(task, target)
    return [task.name for task in tasks]


def prepare() -> Path:
    """Fetch the pinned tasks and write them into the entry."""
    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp) / "incident-arena"
        subprocess.run(
            ["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", REPO_URL, str(checkout)], check=True
        )
        subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", REVISION], check=True)
        names = write_entry(checkout / "tasks", ENTRY_DIR)
    print(f"Prepared {len(names)} Incident Arena tasks at {ENTRY_DIR}")
    return ENTRY_DIR


if __name__ == "__main__":
    prepare()
