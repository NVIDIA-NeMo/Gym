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
"""Run pytest on a worktree with the main checkout's venv, without its editable install shadowing the worktree.

Usage: PYTHONPATH=<worktree> <checkout>/.venv/bin/python run_pytest_isolated.py [--check-imports] <pytest args>

The root venv's editable finder maps every Gym top-level package to the main checkout, so a test run from a
worktree silently imports the main checkout's code. This removes the finder and the editable path hooks before
pytest starts. --check-imports prints where the Gym packages resolve, then exits.
"""

import sys


sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_EditableFinder"]
sys.path[:] = [e for e in sys.path if "__editable__" not in e]
sys.path_hooks[:] = [h for h in sys.path_hooks if "Editable" not in getattr(h, "__qualname__", repr(h))]
sys.path_importer_cache.clear()

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--check-imports"]:
        import importlib

        for name in ("nemo_gym", "benchmarks", "resources_servers", "responses_api_agents", "environment_servers"):
            try:
                module = importlib.import_module(name)
                print(f"{name}: {list(getattr(module, '__path__', [getattr(module, '__file__', '?')]))}")
            except ImportError as error:
                print(f"{name}: not importable ({error})")
        raise SystemExit(0)
    import pytest

    raise SystemExit(pytest.main(args))
