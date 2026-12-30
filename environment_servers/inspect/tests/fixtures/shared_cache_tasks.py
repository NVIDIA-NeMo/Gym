# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A task whose loader rewrites a file in a folder every worker shares on each load, then reads it back."""

import json
import time
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import generate


# One load writes for this long and reads the file back this long after.
WRITE_SECONDS = 0.6
READ_AFTER_SECONDS = 0.6


@task
def toy_rewrites_shared_file(shared_file: str, count: int = 40, wait: float = 0.0) -> Task:
    """Written for one process: the file is emptied and written again record by record, then read back a moment
    later. ``wait`` delays the load, so a test can start loads one into the other."""
    path = Path(shared_file)
    time.sleep(wait)
    with path.open("w", encoding="utf-8") as stream:
        for index in range(count):
            stream.write(json.dumps({"id": f"q{index}", "input": f"Say the word output. ({index})"}) + "\n")
            stream.flush()
            time.sleep(WRITE_SECONDS / count)
    time.sleep(READ_AFTER_SECONDS)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    samples = [Sample(id=record["id"], input=record["input"], target="output") for record in records]
    return Task(dataset=samples, solver=generate(), scorer=includes())


@task
def toy_load_never_returns(marker: str, count: int = 8) -> Task:
    """Loads at once until the file ``marker`` exists; after that its loader never returns."""
    while Path(marker).exists():
        time.sleep(0.2)
    samples = [
        Sample(id=f"q{index}", input=f"Say the word output. ({index})", target="output") for index in range(count)
    ]
    return Task(dataset=samples, solver=generate(), scorer=includes())
