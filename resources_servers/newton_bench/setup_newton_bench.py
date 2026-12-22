# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import subprocess
import sys
from pathlib import Path


_REPO_URL = "https://github.com/HKUST-KnowComp/NewtonBench"
NEWTON_BENCH_PATH = Path(__file__).parent.parent.parent / "NewtonBench"


def ensure_newton_bench() -> None:
    """Clone NewtonBench if not present and ensure it is on sys.path."""
    if not NEWTON_BENCH_PATH.exists():
        logging.info("Cloning NewtonBench into %s", NEWTON_BENCH_PATH)
        subprocess.run(
            ["git", "clone", "--depth=1", _REPO_URL, str(NEWTON_BENCH_PATH)],
            check=True,
        )
    if str(NEWTON_BENCH_PATH) not in sys.path:
        sys.path.insert(0, str(NEWTON_BENCH_PATH))
