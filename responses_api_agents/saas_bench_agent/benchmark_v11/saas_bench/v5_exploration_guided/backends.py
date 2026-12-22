# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/backends.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/backends.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Select app runtime backends independently from the OpenCode actor harness."""

from .common import require


def selected_backend(config, apps):
    default = config.get("backend") or config.get("runtime", {}).get(
        "app_backend", config.get("runtime", {}).get("backend", "enroot")
    )
    overrides = config.get("app_backends", {})
    require(
        default in ["enroot", "podman"]
        and isinstance(overrides, dict)
        and all(v in ["enroot", "podman"] for v in overrides.values()),
        "invalid app runtime backend configuration",
    )
    # Cross-app sessions need one backend that supports every assigned app.
    # Podman can host the other apps as well as the mailbox service requiring
    # real subordinate UID/GID mappings. Never switch backend after a failure.
    return "podman" if any(overrides.get(app, default) == "podman" for app in apps) else default
