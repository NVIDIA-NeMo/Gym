# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/runtime_health.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/runtime_health.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Campaign-scoped circuit breaker for repeated pre-actor startup failures."""

import contextlib
import fcntl
from pathlib import Path

from .common import read, write


@contextlib.contextmanager
def health_state(campaign, app):
    root = Path(campaign) / "runtime_health"
    root.mkdir(parents=True, exist_ok=True)
    # App names originate in the frozen registry; reject path-like caller input.
    if not app or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in app):
        raise ValueError("invalid runtime-health app")
    with (root / (app + ".lock")).open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        path = root / (app + ".json")
        state = read(path) if path.exists() else {"app": app, "consecutive_failures": 0}
        yield state
        write(path, state)


def check(campaign, apps):
    for app in apps:
        with health_state(campaign, app) as state:
            if state["consecutive_failures"] >= 3:
                raise ValueError("runtime_app_blocked_after_repeated_startup_failures: " + app)


def record(campaign, apps, stage=None, error=None):
    for app in apps:
        with health_state(campaign, app) as state:
            if stage is None:
                state.update(consecutive_failures=0, last_outcome="ready")
            else:
                state.update(
                    consecutive_failures=state["consecutive_failures"] + 1,
                    last_outcome="pre_actor_failure",
                    stage=stage,
                    error_type=type(error).__name__,
                )
