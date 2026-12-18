# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import subprocess
import sys
from pathlib import Path


_REPO_URL = "https://github.com/Future-House/ether0"
ETHER0_PATH = Path(__file__).parent / ".ether0"
ETHER0_SRC_PATH = ETHER0_PATH / "src"


def ensure_ether0() -> None:
    if not ETHER0_PATH.exists():
        logging.info("Cloning ether0 into %s", ETHER0_PATH)
        subprocess.run(
            ["git", "clone", "--depth=1", _REPO_URL, str(ETHER0_PATH)],
            check=True,
        )
    if str(ETHER0_SRC_PATH) not in sys.path:
        sys.path.insert(0, str(ETHER0_SRC_PATH))
