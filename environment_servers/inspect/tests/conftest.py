# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the Inspect worker tests. None of these are pytest fixtures, so the test modules import them."""

import os
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from nemo_gym.data.tasks.inspect import WorkerEnvError, ensure_worker_python


# Set to the Python of an environment that already holds inspect_ai to skip building one.
WORKER_PYTHON_ENV = "NEMO_GYM_INSPECT_WORKER_PYTHON"


@cache
def worker_python() -> Path | None:
    """The Python of an Inspect worker environment, built on first use; ``None`` when it cannot be built."""
    preset = os.environ.get(WORKER_PYTHON_ENV)
    if preset:
        return Path(preset)
    try:
        return ensure_worker_python([])
    except (WorkerEnvError, OSError):
        return None


def requires_worker(test: Any) -> Any:
    """Skip a test that runs Inspect when no worker environment with ``inspect_ai`` is available."""
    return pytest.mark.skipif(worker_python() is None, reason="no Inspect worker environment (inspect_ai)")(test)
