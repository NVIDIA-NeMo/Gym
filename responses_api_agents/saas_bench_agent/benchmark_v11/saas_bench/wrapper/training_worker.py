# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/training_worker.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/training_worker.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""One live app slot and one genuine Wrapper episode for captured GRPO."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import signal
import sys
import traceback
from pathlib import Path

from saas_bench.wrapper import HARNESS_VERSION
from saas_bench.wrapper.core import write_json
from saas_bench.wrapper.outcomes import gradeable_actor


def execute(config: dict) -> dict:
    from saas_bench.grpo_environment import bind_environment

    environment_binding = bind_environment(config)
    import yaml

    from saas_bench.opencode.core import inventory, parse_events
    from saas_bench.opencode.smoke_access_setup import install
    from saas_bench.opencode.smoke_runtime_support import configure_cache
    from saas_bench.opencode.worker import claim_slot

    root = Path(config["source_root"]).resolve(strict=True)
    output = Path(config["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "environment_binding.json", environment_binding)
    result = dict(
        task_id=config["task_id"],
        harness_version=HARNESS_VERSION,
        harness_flavor="wrapper",
        status="error",
        mask_sample=True,
        agent_output="",
        trajectory=[],
        native_trajectory=[],
        failure_kind="saas_bench:infrastructure",
        artifacts=str(output),
    )
    slot, sites = None, []
    try:
        if config.get("harness") != "wrapper" or config.get("training_reward_mode") != "llm_judge":
            raise ValueError("Wrapper training requires explicit wrapper/LLM-judge selection")
        if config.get("opencode_compaction_auto") or config.get("opencode_compaction_prune"):
            raise ValueError("Wrapper GRPO requires compaction and pruning OFF")
        configure_cache(config["cache_root"])
        write_json(
            output / "cleanup-environment.json",
            {name: value for name, value in os.environ.items() if name.startswith("ENROOT_")},
        )
        install(output, root, lambda phase: (output / "phase.txt").write_text(phase))
        os.chdir(root)
        task = inventory(root, config["tasks_dir"], config["task_id"], require_verifier=False)[config["task_id"]]
        if task["source_sha256"] != config["source_sha256"]:
            raise ValueError("Prepared wrapper task fingerprint changed")
        os.environ.update(
            SAAS_SLOT_PREFIX="rl_" + output.name[:20],
            SAAS_BENCH_TMP=str(output / "tmp"),
            SAAS_ENROOT_STATE_DIR=str(output / "enroot-state"),
        )
        if os.environ.get("SAAS_NRT_ENROOT", "").lower() in {"1", "true", "yes"}:
            shim = output / "verifier-bin/docker"
            shim.parent.mkdir()
            shim.write_text(
                "#!/bin/sh\nexec "
                + shlex.quote(sys.executable)
                + " "
                + shlex.quote(str(root / "scripts/nrt/docker_enroot_shim.py"))
                + ' "$@"\n'
            )
            shim.chmod(0o700)
            os.environ["PATH"] = str(shim.parent) + os.pathsep + os.environ.get("PATH", "")
        from saas_bench.loader import build_prompt
        from saas_bench.slot import SlotManager
        from saas_bench.wrapper.actor import run_task

        apps = yaml.safe_load((root / "saas_bench/apps.yaml").read_text())["apps"]
        with claim_slot(Path(config["slot_lock_root"]), config["slot_capacity"]) as slot_id:
            slot = SlotManager(apps, slot_id)
            sites = task["meta"]["meta_data"]["sites"]
            try:
                slot.start_apps(sites, hostname=config["hostname"])
                ports = slot.get_port_map(sites)
                write_json(
                    output / "assigned_origins.json",
                    {
                        "origins": [f"http://{config['hostname']}:{p}" for p in ports.values()],
                        "slot_id": slot_id,
                    },
                )
                prompt, todo, _ = build_prompt(task, ports, config["hostname"], slot=slot)
                endpoint = config["endpoint"]
                os.environ.update(
                    LLM_BASE_URL=endpoint,
                    LLM_API_KEY="EMPTY",
                    LLM_MODEL=config["model"],
                    SAAS_WRAPPER_ACTOR_BASE_URL=endpoint,
                    SAAS_WRAPPER_ACTOR_API_KEY="EMPTY",
                    SAAS_WRAPPER_OUTER_BASE_URL=endpoint,
                    SAAS_WRAPPER_OUTER_API_KEY="EMPTY",
                    SAAS_WRAPPER_OPENCODE=config["command"],
                    SAAS_WRAPPER_ACTOR_TIMEOUT=str(config["agent_timeout"]),
                    SAAS_WRAPPER_OUTER_CONTEXT_TOKENS="65536",
                    SAAS_WRAPPER_OUTER_OUTPUT_TOKENS="16384",
                )
                runtime = dict(
                    version="wrapper-grpo-2",
                    temperature=1.0,
                    top_p=1.0,
                    context_tokens=config["context_tokens"],
                    output_tokens=config["output_tokens"],
                    model_call_timeout_s=config["model_call_timeout_ms"] / 1000,
                    browser_executable=config["browser_executable"],
                )
                browser_root = output / "browser"
                browser_root.mkdir()
                (output / "prompt.txt").write_text(prompt)
                (output / "phase.txt").write_text("wrapper_actor")
                native = asyncio.run(
                    run_task(
                        task,
                        config["model"],
                        prompt,
                        str(browser_root),
                        max_steps=config["max_steps"],
                        slot_id=slot_id,
                        todo_md=todo,
                        run_idx=0,
                        input_files=[str(root / p) for p in task["input_paths"]],
                        allowed_local_origins=[f"http://{config['hostname']}:{p}" for p in ports.values()],
                        training_runtime=runtime,
                    )
                )
                events_path = browser_root / "wrapper" / (task["task_id"] + "_r0") / "opencode.events.jsonl"
                events, _ = parse_events(events_path.read_text()) if events_path.exists() else ([], "")
                result.update(
                    native_trajectory=events,
                    trajectory=events,
                    browser_use_trajectory=native.get("trajectory", []),
                    agent_output=native.get("agent_output", ""),
                    error=native.get("error"),
                )
                if not gradeable_actor(native):
                    raise RuntimeError("Wrapper delegation/native actor failed; inspect retained artifacts")
                witnesses = events_path.parent / "inner_served_responses.jsonl"
                result["inner_model_witnesses"] = [json.loads(line) for line in witnesses.read_text().splitlines()]
                result.update(
                    status="completed",
                    failure_kind=None,
                    training_judge_pending=True,
                    actor_status=native.get("status"),
                    termination=native.get("termination"),
                    failure_origin=native.get("failure_origin"),
                    verify={"status": "UNJUDGED"},
                    reward=0.0,
                    mask_sample=True,
                    execution_health={
                        "termination": "final_response",
                        "execution_healthy": True,
                        "task_success": None,
                        "inner_steps": len(native.get("trajectory", [])),
                    },
                )
            finally:
                slot.stop_apps(sites)
    except (Exception, SystemExit) as error:
        result.update(
            status="error",
            mask_sample=True,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
    finally:
        write_json(output / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = json.loads(parser.parse_args().config.read_text())

    def terminate(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit("Wrapper training episode cancelled")

    signal.signal(signal.SIGTERM, terminate)
    result = execute(config)
    raise SystemExit(0 if result["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
