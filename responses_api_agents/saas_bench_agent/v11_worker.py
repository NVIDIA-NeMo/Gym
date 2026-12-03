# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated OpenCode + browser-use MCP episode; never load private GRPO judge inputs."""

import argparse
import hashlib
import json
import os
import shlex
import signal
import sys
from pathlib import Path


def execute(config: dict) -> dict:
    """Bind the admitted app release before importing app runtime or Browser-Use."""
    for key in ["SAAS_OPENSANDBOX_SETTINGS", "SAAS_SANDBOX_VERIFIER_SOCKET"]:
        os.environ.pop(key, None)
    from saas_bench.chrome_startup import POLICY
    from saas_bench.grpo_environment import bind_environment

    bind_environment(config)
    output = Path(config["output"])
    if config.get("environment_backend") == "opensandbox":
        output.mkdir(parents=True, exist_ok=True)
        settings = {
            "source_root": config["source_root"],
            "output": str(output),
            "image_manifest": str(Path(config["source_root"]) / "oci-images.json"),
            "secret_file": config["opensandbox_secret_file"],
            "rpc_dir": config["opensandbox_rpc_dir"],
            "episode_id": hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:40],
            "controller_python": config["opensandbox_controller_python"],
            "controller_environment": config["opensandbox_controller_environment"],
            "ttl_s": config["episode_timeout"] + 600,
            "timeout_s": min(config["episode_timeout"], 1200),
            "ready_timeout_s": config["opensandbox_ready_timeout_s"],
            "shared_storage": config["opensandbox_shared_storage"],
            "tls_verify": config["opensandbox_tls_verify"],
            "resources": {
                "cpu": config["opensandbox_cpu"],
                "memory_mib": config["opensandbox_memory_mib"],
                "disk_gib": config["opensandbox_disk_gib"],
            },
        }
        settings_path = output / "sandbox-settings.json"
        settings_path.write_text(json.dumps(settings))
        os.environ["SAAS_OPENSANDBOX_SETTINGS"] = str(settings_path)
        shim = output / "sandbox-verifier-bin/docker"
        shim.parent.mkdir(exist_ok=True)
        shim.write_text(
            "#!/bin/sh\nexec "
            + shlex.quote(sys.executable)
            + ' -m responses_api_agents.saas_bench_agent.sandbox_docker "$@"\n'
        )
        shim.chmod(0o700)
        os.environ["PATH"] = str(shim.parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ.update(
        SAAS_WRAPPER_FORCE_DELEGATION="1",
        SAAS_MAX_REPEATED_STATE_ACTIONS="0",
        SAAS_SDG_DOM_REFRESH="0",
        SAAS_WRAPPER_ACTOR_PROFILE=config["token_profile"],
        SAAS_WRAPPER_PURPOSE=config.get("purpose", "evaluation"),
        SAAS_WRAPPER_OUTER_CONTEXT_TOKENS="65536",
        SAAS_WRAPPER_OUTER_OUTPUT_TOKENS="16384",
        SAAS_WRAPPER_OUTER_BASE_URL=config["endpoint"],
        SAAS_WRAPPER_OUTER_API_KEY="EMPTY",
        SAAS_WRAPPER_ACTOR_BASE_URL=config["endpoint"],
        SAAS_WRAPPER_ACTOR_API_KEY="EMPTY",
        SAAS_CHROME_STARTUP_POLICY=POLICY,
        SAAS_CHROME_DIAGNOSTIC_DIR=str(output / "chrome-startup"),
        SAAS_CHROME_LOCAL_ROOT="/tmp",
        BROWSER_USE_CONFIG_DIR=str(output / "browser-use-config"),
    )
    if config.get("purpose") == "grpo":
        os.environ.pop("SAAS_EVAL_TOKEN_SETTINGS", None)
        from saas_bench.wrapper.training_worker import execute as run
    else:
        if config["token_profile"] == "teammate":
            for key in ["SAAS_EVAL_TOKEN_SETTINGS", "SAAS_LLM_CONTEXT_WINDOW", "SAAS_LLM_TOP_P"]:
                os.environ.pop(key, None)
            os.environ.update(SAAS_LLM_MAX_TOKENS=str(config["output_tokens"]), SAAS_LLM_TEMPERATURE="0.2")
        else:
            os.environ["SAAS_EVAL_TOKEN_SETTINGS"] = config["token_profile"]
        from saas_bench.wrapper.worker import execute as run
    return run(config)


def main() -> int:
    """Preserve worker-owned cleanup when the Gym parent cancels an episode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit("Episode cancelled")

    signal.signal(signal.SIGTERM, terminate)
    result = execute(json.loads(args.config.read_text()))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
