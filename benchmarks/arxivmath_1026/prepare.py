# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import load_dataset

from resources_servers.math_correctness_llm_judge.task_data import TaskData


OUTPUT_FPATH = Path(__file__).resolve().parent / "data" / "arxivmath_1026_benchmark.jsonl"
HF_REPO_ID = "MathArena/arxivmath-1026"
HF_REVISION = "6ce1561346eaf0009b8d6f1b24c25fe2e754fded"  # pragma: allowlist secret
NUM_TASKS = 47


def prepare() -> Path:
    """Prepare the pinned October questions and their exact reference answers."""
    source = load_dataset(HF_REPO_ID, split="train", revision=HF_REVISION)
    if len(source) != NUM_TASKS:
        raise ValueError(f"Expected {NUM_TASKS} ArXivMath problems, got {len(source)}")

    rows = []
    problem_ids: set[int] = set()
    for row in source:
        problem_idx = row["problem_idx"]
        if type(problem_idx) is not int or not 1 <= problem_idx <= NUM_TASKS or problem_idx in problem_ids:
            raise ValueError(f"Invalid or duplicate ArXivMath problem_idx: {problem_idx!r}")
        problem_ids.add(problem_idx)
        for field in ("problem", "answer"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"ArXivMath problem {problem_idx} has no nonempty {field!r} text")
        task = TaskData(task_id=str(problem_idx), question=row["problem"], expected_answer=row["answer"])
        rows.append(task.model_dump())

    OUTPUT_FPATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_FPATH.parent) as temp_dir:
        temp_path = Path(temp_dir) / OUTPUT_FPATH.name
        temp_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        temp_path.replace(OUTPUT_FPATH)
    return OUTPUT_FPATH


if __name__ == "__main__":
    print(prepare())
