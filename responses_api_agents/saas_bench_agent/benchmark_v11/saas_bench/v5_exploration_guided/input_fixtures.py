# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/input_fixtures.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/input_fixtures.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Freeze explicitly supplied upload fixtures and expose only assigned-app files."""

import shutil
from pathlib import Path

from .common import require


def freeze_inputs(config, root, selected):
    root = Path(root)
    inputs = config.get("input_files", {})
    require(
        isinstance(inputs, dict) and set(inputs) <= set(selected), "input_files must map selected apps to file lists"
    )
    frozen = {}
    for app, paths in inputs.items():
        require(isinstance(paths, list), "input_files app entry must be a list")
        frozen[app] = []
        for index, value in enumerate(paths):
            path = Path(value).resolve()
            require(path.is_file(), "missing supplied input fixture: " + str(path))
            target = root / "input_fixtures" / app / ("%03d_" % index + path.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            frozen[app].append(str(target.resolve()))
    config["input_files"] = frozen


def assigned_inputs(config, apps):
    return [path for app in apps for path in config.get("input_files", {}).get(app, [])]
