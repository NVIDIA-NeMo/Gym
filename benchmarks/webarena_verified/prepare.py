# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Materialize stable task identifiers from the pinned ServiceNow release."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from environment_servers.webarena_verified.protocol import CATALOG_SHA256, RUNNERS, TASKSET


OUTPUT = Path(__file__).parent / "data" / "tasks.jsonl"


SOURCE_URL = (
    "https://raw.githubusercontent.com/ServiceNow/WebArena-Verified/"
    "6473f72db5dcefc97b5725b59e734504edc28a21/assets/dataset/webarena-verified.json"
)


def prepare(output: Path = OUTPUT, source: Path | None = None) -> Path:
    if source is None:
        with urlopen(SOURCE_URL, timeout=60) as response:
            catalog = response.read()
    else:
        catalog = Path(source).read_bytes()
    if hashlib.sha256(catalog).hexdigest() != CATALOG_SHA256:
        raise ValueError("WebArena-Verified catalog checksum mismatch")
    rows = []
    counts = Counter()
    ids = set()
    for task in json.loads(catalog):
        sites = task["sites"]
        if len(sites) != 1 or sites[0] not in RUNNERS or len(task["start_urls"]) != 1:
            continue
        site = sites[0]
        if site == "shopping_admin" and not any(
            rule["evaluator"] == "AgentResponseEvaluator" and rule["expected"]["task_type"] == "mutate"
            for rule in task["eval"]
        ):
            continue
        task_id = task["task_id"]
        if task_id in ids:
            raise ValueError(f"Duplicate task {task_id}")
        ids.add(task_id)
        counts[site] += 1
        rows.append({"task_id": {"taskset": TASKSET, "task_id": str(task_id)}, "task_input": {"site": site}})
    if counts != {"shopping_admin": 78, "gitlab": 180, "reddit": 106}:
        raise ValueError(f"Unexpected WebArena-Verified population {counts}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    Path(handle.name).replace(output)
    return output


if __name__ == "__main__":
    prepare()
