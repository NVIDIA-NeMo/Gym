# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fetch RSI Bench's task folders at the pinned commit into the `rsi_bench` dataset entry.

RSI Bench (https://github.com/scaleapi/rsi-benchmark, MIT) ships its tasks as Harbor task folders under `tasks/`.
They are not in Harbor's registry or package store, so this script clones the repository at `COMMIT` (sparse,
`tasks/` only) and copies every task folder into `environments/harbor/rsi_bench/`, where `.gitignore` keeps them out
of the checkout beside the committed `dataset.toml` and `README.md`. The folders are copied byte for byte: their
`task.toml` anchors (`[metadata.reward]`) are what `score.py` normalizes against.

    python -m benchmarks.rsi_bench.prepare
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


REPOSITORY = "https://github.com/scaleapi/rsi-benchmark.git"
# 2026-12-01; the commit whose 45 tasks the public leaderboard scores (plus two it does not list).
COMMIT = "a7c98366fae813151ea5bf70065f978d68447daa"
GYM_ROOT = Path(__file__).resolve().parents[2]
ENTRY_DIR = GYM_ROOT / "environments" / "harbor" / "rsi_bench"
# The files the entry commits; everything else in its folder is a fetched task folder or a record prepare writes.
ENTRY_FILES = {"README.md", "dataset.toml"}


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def fetch(entry_dir: Path = ENTRY_DIR, commit: str = COMMIT, repository: str = REPOSITORY) -> list[str]:
    """Replace the entry's task folders with the ones `commit` holds; return their names."""
    with tempfile.TemporaryDirectory(prefix="rsi-bench-") as tmp:
        clone = Path(tmp) / "repo"
        _git("clone", "--quiet", "--filter=blob:none", "--no-checkout", "--", repository, str(clone))
        _git("sparse-checkout", "set", "--no-cone", "--", "tasks/", cwd=clone)
        _git("checkout", "--quiet", commit, cwd=clone)
        tasks = sorted(p.parent.name for p in (clone / "tasks").glob("*/task.toml"))
        if not tasks:
            raise SystemExit(f"{repository}@{commit[:12]} has no tasks/*/task.toml")
        for name in tasks:
            destination = entry_dir / name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(clone / "tasks" / name, destination, symlinks=True)
    stale = [p.name for p in entry_dir.iterdir() if p.is_dir() and (p / "task.toml").is_file() and p.name not in tasks]
    for name in stale:
        shutil.rmtree(entry_dir / name)
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--commit", default=COMMIT, help="Commit of the RSI Bench repository to fetch.")
    args = parser.parse_args()
    tasks = fetch(commit=args.commit)
    print(f"Wrote {len(tasks)} RSI Bench tasks at {args.commit[:12]} to {ENTRY_DIR}")


if __name__ == "__main__":
    main()
