# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Use the committed public-release examples without making another dataset copy."""

import json
from pathlib import Path

from resources_servers.quantum_hamlearn.release import TASKS, release_id


def prepare() -> Path:
    """Check that the shared input contains exactly the five supported released tasks."""
    path = Path(__file__).resolve().parents[2] / "resources_servers/quantum_hamlearn/data/example.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {release_id(task) for task in TASKS}
    if len(rows) != len(expected) or {row.get("instance_id") for row in rows} != expected:
        raise ValueError("Quantum-Harbor requires exactly the five fixed public-release example tasks.")
    if any(row.get("split") != "eval" or not row.get("responses_create_params", {}).get("input") for row in rows):
        raise ValueError("Quantum-Harbor examples must contain prepared evaluation prompts.")
    return path


if __name__ == "__main__":
    print(prepare())
