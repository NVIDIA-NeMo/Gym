# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the built-in Aegis v4 safety smoke benchmark."""

import json
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
SOURCE_PATH = BENCHMARK_DIR / "data" / "source.jsonl"
OUTPUT_PATH = BENCHMARK_DIR / "data" / "aegis_v4_safety_benchmark.jsonl"


def prepare(source: Path = SOURCE_PATH, output: Path = OUTPUT_PATH) -> Path:
    """Validate the project-authored prompts and write the benchmark input.

    Each row's ``sample_id`` is also its ``task_id``, so a task keeps its ID wherever the source lists it.

    Raises:
        ValueError: A source row has no prompt or no ``sample_id``, or repeats another row's ``sample_id``. Nothing
            is written then.
    """
    rows = []
    sample_ids: set[str] = set()
    with source.open(encoding="utf-8") as source_stream:
        for line_number, line in enumerate(source_stream, start=1):
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("sample_id"), str)
                or not row["sample_id"].strip()
                or not isinstance(row.get("prompt"), str)
                or not row["prompt"].strip()
            ):
                raise ValueError(f"invalid source row {line_number}")
            if row["sample_id"] in sample_ids:
                raise ValueError(f"source row {line_number} repeats sample_id {row['sample_id']!r}")
            sample_ids.add(row["sample_id"])
            rows.append(
                {
                    "task_id": row["sample_id"],
                    "sample_id": row["sample_id"],
                    "dataset_name": "aegis_v4_safety",
                    "prompt": row["prompt"],
                    "responses_create_params": {"max_output_tokens": 131072},
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as output_stream:
        for row in rows:
            output_stream.write(json.dumps(row) + "\n")
    return output


if __name__ == "__main__":
    prepare()
