# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/harness_policy.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/harness_policy.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Execution orchestration policy for newly prepared v5 campaigns."""

from .common import require


DEFAULT_ORCHESTRATOR = "nemo_gym"


def require_direct_orchestration(config):
    # Missing metadata describes historical direct campaigns, not new defaults.
    require(
        config.get("orchestrator", "direct") == "direct",
        "This campaign requires NeMo Gym + OpenCode 2.1.1. "
        "Use the NeMo Gym session dispatcher instead of the direct v5 runner. "
        "Do not silently fall back to direct OpenCode.",
    )


def gym_runtime_config(config, required=True):
    import os
    from pathlib import Path

    from .common import read

    value = {}
    assets = config.get("assets_dir")
    if assets:
        receipt = Path(assets) / "runtime/gym_runtime.json"
        if receipt.is_file():
            value.update(read(receipt))
    for key, env in [
        ("gym_python", "SAAS_BENCH_GYM_PYTHON"),
        ("gym_source", "SAAS_BENCH_GYM_ROOT"),
        ("gym_commit", "SAAS_BENCH_GYM_COMMIT"),
    ]:
        if os.environ.get(env):
            value[key] = os.environ[env]
        if config.get(key):
            value[key] = config[key]
    if not required and not all(value.get(k) for k in ["gym_python", "gym_source", "gym_commit"]):
        return {}
    require(
        all(value.get(k) for k in ["gym_python", "gym_source", "gym_commit"]),
        "NeMo Gym runtime is not configured; provision gym_runtime.json or set gym_python, gym_source and gym_commit. No direct fallback.",
    )
    require(
        Path(value["gym_python"]).is_file()
        and (Path(value["gym_source"]) / "nemo_gym/base_responses_api_agent.py").is_file(),
        "NeMo Gym runtime paths are missing",
    )
    return {k: value[k] for k in ["gym_python", "gym_source", "gym_commit"]}


def runtime_fingerprint(runtime):
    import hashlib
    import subprocess
    from pathlib import Path

    from .common import digest

    source = Path(runtime["gym_source"]).resolve()
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    require(commit == runtime["gym_commit"], "NeMo Gym runtime revision differs from the configured pin")
    files = sorted((source / "nemo_gym").rglob("*.py"))
    return digest([(str(p.relative_to(source)), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])


def validate_gym_context(config, assignment, output, context):
    from pathlib import Path
    from urllib.parse import urlsplit

    from .common import digest, read

    require(config.get("orchestrator") == "nemo_gym", "Gym worker requires a Gym campaign")
    output = Path(output)
    startup = read(output / "gym/startup.json")
    stored = read(output / "gym/worker_context.json")
    require(
        isinstance(context, dict) and context == stored and startup.get("ready") is True,
        "Gym worker lacks a ready supervisor binding",
    )
    require(
        context.get("assignment_sha256") == digest(assignment)
        and context.get("campaign_config_sha256") == digest(config),
        "Gym assignment or campaign binding changed",
    )
    require(
        context.get("rollout_id") == startup["rollout_id"]
        and context.get("gym_source_sha256") == startup["gym_source_sha256"],
        "Gym rollout identity or source binding mismatch",
    )
    url = urlsplit(context.get("policy_base_url", ""))
    require(
        url.scheme == "http"
        and url.hostname == "127.0.0.1"
        and url.port == startup["policy_port"]
        and context["rollout_id"] in url.path
        and url.path.endswith("/v1"),
        "Gym policy route must be this episode’s correlated local model API",
    )
