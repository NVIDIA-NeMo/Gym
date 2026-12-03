# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated OpenCode + browser-use MCP episode; never load private GRPO judge inputs."""

import argparse
import json
import os
import signal
from pathlib import Path


def execute(config: dict) -> dict:
    """Bind the admitted app release before importing app runtime or Browser-Use."""
    from saas_bench.grpo_environment import bind_environment

    bind_environment(config)
    output = Path(config["output"])
    os.environ.update(
        SAAS_WRAPPER_FORCE_DELEGATION="1",
        SAAS_WRAPPER_OUTER_CONTEXT_TOKENS="65536",
        SAAS_WRAPPER_OUTER_OUTPUT_TOKENS="16384",
        SAAS_WRAPPER_OUTER_BASE_URL=config["endpoint"],
        SAAS_WRAPPER_OUTER_API_KEY="EMPTY",
        SAAS_WRAPPER_ACTOR_BASE_URL=config["endpoint"],
        SAAS_WRAPPER_ACTOR_API_KEY="EMPTY",
        SAAS_CHROME_STARTUP_POLICY="ultra_v3",
        BROWSER_USE_CONFIG_DIR=str(output / "browser-use-config"),
    )
    if config.get("purpose") == "grpo":
        os.environ.pop("SAAS_EVAL_TOKEN_SETTINGS", None)
        from saas_bench.wrapper.training_worker import execute as run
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
