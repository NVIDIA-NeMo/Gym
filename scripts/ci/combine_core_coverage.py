#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Require all four core inputs and sandbox coverage before enforcing the configured gate."""

import subprocess
import sys
from pathlib import Path


def combine(directory: Path) -> None:
    inputs = [directory / f".coverage.core-{index}" for index in range(4)]
    inputs.append(directory / ".coverage.sandbox")
    for path in inputs:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty coverage input: {path}")
    subprocess.run([sys.executable, "-m", "coverage", "combine", "--keep", *map(str, inputs)], check=True)
    from coverage import Coverage

    coverage = Coverage()
    coverage.load()
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0"))
    # Shards can execute dependency-cache helpers and synthetic code (e.g. x.py).
    # Those sources aren't portable artifacts. Keep every measured repository
    # source, including tracked files that are missing, so reporting fails closed.
    sources = sorted(coverage.get_data().measured_files() & tracked)
    if not sources:
        raise ValueError("No tracked repository sources in combined coverage")
    # fail_under, precision and exclusions remain owned by pyproject.toml.
    subprocess.run([sys.executable, "-m", "coverage", "report", "--show-missing", *sources], check=True)


if __name__ == "__main__":
    combine(Path(sys.argv[1]))
