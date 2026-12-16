# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import load_dataset


OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "brokenarxiv_1026_benchmark.jsonl"
HF_REPO_ID = "MathArena/brokenarxiv-1026"
HF_REVISION = "d4ebead63bc11a66491edbd27c1b2b8c3b9986c3"  # pragma: allowlist secret
NUM_TASKS = 54
MAX_POINTS = 3


def prepare() -> Path:
    """Prepare the pinned October statements and their judge-only references."""
    source = load_dataset(HF_REPO_ID, split="train", revision=HF_REVISION)
    if len(source) != NUM_TASKS:
        raise ValueError(f"Expected {NUM_TASKS} BrokenArXiv problems, got {len(source)}")

    rows = []
    problem_ids: set[int] = set()
    for row in source:
        problem_idx = row["problem_idx"]
        if type(problem_idx) is not int or not 1 <= problem_idx <= NUM_TASKS or problem_idx in problem_ids:
            raise ValueError(f"Invalid or duplicate BrokenArXiv problem_idx: {problem_idx!r}")
        problem_ids.add(problem_idx)
        if row["points"] != MAX_POINTS:
            raise ValueError(
                f"BrokenArXiv problem {problem_idx} declares {row['points']!r} points, expected {MAX_POINTS}"
            )
        for field in ("problem", "original_problem"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"BrokenArXiv problem {problem_idx} has no nonempty {field!r} text")
        rows.append(
            {"task_id": str(problem_idx), "question": row["problem"], "original_problem": row["original_problem"]}
        )

    OUTPUT_FPATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_FPATH.parent) as temp_dir:
        temp_path = Path(temp_dir) / OUTPUT_FPATH.name
        temp_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        temp_path.replace(OUTPUT_FPATH)
    return OUTPUT_FPATH


if __name__ == "__main__":
    print(prepare())
