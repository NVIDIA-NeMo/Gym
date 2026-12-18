# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Isolated OpenCode + browser-use MCP episode; never load private GRPO judge inputs."""

import argparse
import json
import os
import signal
from pathlib import Path


def execute(config: dict) -> dict:
    """Set up the v1.1 worker and delegate to the selected wrapper."""
    from saas_bench.chrome_startup import POLICY

    # The training wrapper binds and verifies the frozen environment before
    # importing the app runtime. The evaluation wrapper needs that here.
    purpose = config.get("purpose", "evaluation")
    if purpose != "grpo":
        from saas_bench.grpo_environment import bind_environment

        bind_environment(config)
    output = Path(config["output"])
    os.environ.update(
        SAAS_WRAPPER_FORCE_DELEGATION="1",
        SAAS_MAX_REPEATED_STATE_ACTIONS="0",
        SAAS_SDG_DOM_REFRESH="0",
        SAAS_WRAPPER_ACTOR_PROFILE=config["token_profile"],
        SAAS_WRAPPER_PURPOSE=purpose,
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
    if purpose == "grpo":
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
