# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn an Inspect AI task reference into NeMo Gym materialized rows, one row per sample.

``inspect:<package>/<task>`` names a task an installed package registers with Inspect, and
``inspect:<file.py>@<task>`` a task defined in a file. Gym never imports ``inspect_ai`` or an eval's code in its
own process: both run in an Inspect worker, a separate process with its own Python environment
(:mod:`nemo_gym.data.tasks.inspect.worker_env`). The ``inspect`` Environment Server runs the rows.

This package is the Inspect task format's public API.
Code outside ``nemo_gym/`` imports Inspect names from ``nemo_gym.data.tasks.inspect``, not from ``nemo_gym.data``.
"""

# Public API
from typing import TYPE_CHECKING

from nemo_gym._public_api import lazy_exports


if TYPE_CHECKING:
    from nemo_gym.data.tasks.inspect.prepare import (
        PreparedInspectTask,
        build_run,
        prepare_target,
        row_task_id,
        run_config,
        settings_from_overrides,
    )
    from nemo_gym.data.tasks.inspect.reference import (
        REF_PREFIX,
        InspectTargetError,
        InspectTaskRef,
        is_inspect_ref,
        parse_ref,
        resolve_row_reference,
        row_taskset,
    )
    from nemo_gym.data.tasks.inspect.worker_env import (
        WorkerEnvError,
        ensure_worker_python,
        fresh_worker_home,
        read_worker_messages,
        run_worker_command,
        signal_worker_group,
        worker_command,
        worker_environment,
    )

_PUBLIC_API = {
    "REF_PREFIX": "reference",
    "InspectTargetError": "reference",
    "InspectTaskRef": "reference",
    "PreparedInspectTask": "prepare",
    "WorkerEnvError": "worker_env",
    "build_run": "prepare",
    "ensure_worker_python": "worker_env",
    "fresh_worker_home": "worker_env",
    "is_inspect_ref": "reference",
    "parse_ref": "reference",
    "prepare_target": "prepare",
    "read_worker_messages": "worker_env",
    "resolve_row_reference": "reference",
    "row_task_id": "prepare",
    "row_taskset": "reference",
    "run_config": "prepare",
    "run_worker_command": "worker_env",
    "settings_from_overrides": "prepare",
    "signal_worker_group": "worker_env",
    "worker_command": "worker_env",
    "worker_environment": "worker_env",
}
__getattr__, __dir__ = lazy_exports(__name__, _PUBLIC_API)
__all__ = sorted(_PUBLIC_API)
