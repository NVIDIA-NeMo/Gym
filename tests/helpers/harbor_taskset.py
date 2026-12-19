# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write a valid benchmark entry for local task-folder tests."""

from pathlib import Path

import yaml


def write_taskset(folder: Path, *, name: str, version: str) -> None:
    """Add catalog metadata without changing any tasks."""
    fields = {
        "name": name,
        "version": version,
        "kind": "benchmark",
        "description": "Run a small fixture",
        "maintainers": ["example"],
        "capabilities": ["coding"],
        "domains": "unknown",
        "licensing": "Apache-2.0",
        "requirements": {"gpu": False, "network": "no-network"},
        "primary_metric": "mean/reward",
        "data_access": "public",
        "intended_use": "evaluation",
    }
    (folder / "taskset.yaml").write_text(yaml.safe_dump(fields))
