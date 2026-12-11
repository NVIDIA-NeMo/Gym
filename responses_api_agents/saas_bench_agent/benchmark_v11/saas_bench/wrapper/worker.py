# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/worker.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/worker.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gym adapter for the OpenCode + browser-use MCP agent using the native SaaS app lifecycle."""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

from saas_bench.wrapper import HARNESS_VERSION
from saas_bench.wrapper.core import scoreable, write_json


def execute(config: dict) -> dict:
    from saas_bench.opencode.core import inventory, parse_events
    from saas_bench.opencode.worker import claim_slot

    output = Path(config["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "task_id": config["task_id"],
        "status": "error",
        "mask_sample": True,
        "harness_version": HARNESS_VERSION,
        "artifacts": str(output),
        "trajectory": [],
        "native_trajectory": [],
        "failure_kind": "saas_bench:infrastructure",
    }
    from saas_bench.wrapper.outcomes import gradeable_actor

    try:
        root = Path(config["source_root"]).resolve(strict=True)
        import importlib.metadata

        profile_path = os.environ.get("SAAS_WRAPPER_PROFILE_PATH")
        if profile_path:
            profile = json.loads(Path(profile_path).read_text())
            expected = profile["package_versions"]
            if sys.version.split()[0] != profile["runtime"]["python_version"]:
                raise ValueError("Wrapper native Python differs from the qualified profile")
            if any(importlib.metadata.version(name) != version for name, version in expected.items()):
                raise ValueError("Wrapper native packages differ from the qualified profile")
        if config.get("harness_version", HARNESS_VERSION) != HARNESS_VERSION:
            raise ValueError("Wrapper dataset version mismatch; prepare fresh rows")
        if config.get("training_reward_mode", "native") != "native":
            raise ValueError("OpenCode + browser-use MCP agent supports native evaluation only")
        task = inventory(root, config.get("tasks_dir", "tasks"), config["task_id"])[config["task_id"]]
        if task["source_sha256"] != config["source_sha256"]:
            raise ValueError("Prepared task fingerprint differs from runtime source")
        # The inner actor talks directly to its OpenAI-compatible endpoint.
        # The outer OpenCode launcher can use the Gym proxy independently.
        if not os.environ.get("SAAS_WRAPPER_ACTOR_BASE_URL") or not os.environ.get("SAAS_WRAPPER_ACTOR_API_KEY"):
            raise ValueError(
                "Wrapper Gym worker requires SAAS_WRAPPER_ACTOR_BASE_URL and SAAS_WRAPPER_ACTOR_API_KEY; LLM_* may belong to the judge"
            )
        os.environ.update(
            SAAS_BENCH_HARNESS="wrapper",
            SAAS_SLOT_PREFIX="wr_" + output.name[:20],
            SAAS_BENCH_TMP=str(output / "tmp"),
            SAAS_ENROOT_STATE_DIR=str(output / "enroot-state"),
            SAAS_WRAPPER_OPENCODE=config.get("command", "opencode"),
            SAAS_WRAPPER_ACTOR_TIMEOUT=str(config["agent_timeout"]),
        )
        os.environ.setdefault("SAAS_WRAPPER_OUTER_BASE_URL", config["endpoint"])
        if os.environ.get("SAAS_NRT_ENROOT", "").lower() in {"1", "true", "yes"}:
            shim_dir = output / "verifier-bin"
            shim_dir.mkdir(exist_ok=True)
            shim = shim_dir / "docker"
            shim.write_text(
                "#!/bin/sh\nexec "
                + shlex.quote(sys.executable)
                + " "
                + shlex.quote(str(root / "scripts/nrt/docker_enroot_shim.py"))
                + ' "$@"\n'
            )
            shim.chmod(0o700)
            os.environ["PATH"] = str(shim_dir) + os.pathsep + os.environ.get("PATH", "")
        os.chdir(root)
        from saas_bench.opencode.verifier import native_verification_outcome
        from saas_bench.wrapper.native_run import _load_apps_config, _run_one

        apps = _load_apps_config(str(root / "saas_bench/apps.yaml"))
        native = output / "native"
        native.mkdir(exist_ok=True)
        with claim_slot(
            Path(config.get("slot_lock_root", "/tmp/saas-opencode-slots")), config["slot_capacity"]
        ) as slot:
            actor = _run_one(
                task,
                slot,
                apps,
                config["model"],
                str(native),
                config["max_steps"],
                config.get("hostname", "localhost"),
                True,
                tasks_dir=str(root / config.get("tasks_dir", "tasks")),
                inconclusive_verification_retries=config.get("inconclusive_verification_retries", 1),
            )
        verify_path = native / f"{task['task_id']}_r0_verify.json"
        verify = json.loads(verify_path.read_text()) if verify_path.exists() else {}
        events_path = native / "wrapper" / f"{task['task_id']}_r0" / "opencode.events.jsonl"
        events, _ = parse_events(events_path.read_text()) if events_path.exists() else ([], "")
        verdict = native_verification_outcome(verify)
        valid = scoreable(actor, verify)
        result.update(
            status="completed" if valid else "error",
            mask_sample=not valid,
            verify=verify,
            agent_output=actor.get("agent_output", ""),
            trajectory=events,
            native_trajectory=events,
            browser_use_trajectory=actor.get("trajectory", []),
            error=actor.get("error"),
            actor_status=actor.get("status"),
            termination=actor.get("termination"),
            failure_origin=actor.get("failure_origin"),
            execution_health={
                "termination": "final_response" if valid else "native_error",
                "execution_healthy": valid,
            },
            failure_kind=None
            if valid
            else "saas_bench:verifier"
            if verdict.get("mask_sample") and gradeable_actor(actor)
            else "saas_bench:infrastructure",
            verifier_diagnostics=verdict.get("verifier_diagnostics", {}) if gradeable_actor(actor) else {},
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        write_json(output / "result.json", result)
    return result
