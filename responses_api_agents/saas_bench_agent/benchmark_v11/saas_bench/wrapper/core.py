# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/core.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/core.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wrapper protocol and configuration; no browser imports or model calls."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

from saas_bench.wrapper import HARNESS_VERSION
from saas_bench.wrapper.outcomes import gradeable_actor


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def scoreable(actor: dict, verify: dict) -> bool:
    score = verify.get("score")
    valid = (
        gradeable_actor(actor)
        and actor.get("harness_version") == HARNESS_VERSION
        and not actor.get("mask_sample", True)
        and verify.get("status") in {"PASS", "FAIL"}
        and not verify.get("error")
        and isinstance(score, (int, float))
        and not isinstance(score, bool)
        and math.isfinite(score)
        and 0 <= score <= 1
    )

    if not valid:
        return False
    from saas_bench.opencode.verifier import native_verification_outcome

    return not native_verification_outcome(verify)["mask_sample"]


def outer_config(
    episode: Path,
    python: str,
    endpoint: str,
    model: str,
    timeout: float,
    *,
    context_tokens: int = 65536,
    output_tokens: int = 1024,
) -> dict:
    if not 0 < output_tokens < context_tokens:
        raise ValueError("Invalid outer context/output budgets")
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"wrapper/{model}",
        "share": "disabled",
        "autoupdate": False,
        "snapshot": False,
        "compaction": {"auto": False, "prune": False},
        "provider": {
            "wrapper": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "baseURL": endpoint.rstrip("/"),
                    "apiKey": "{env:SAAS_WRAPPER_OUTER_API_KEY}",
                    "timeout": int((timeout + 60) * 1000),
                },
                "models": {model: {"name": model, "limit": {"context": context_tokens, "output": output_tokens}}},
            }
        },
        "agent": {
            "build": {
                "steps": 3,
                "prompt": (
                    "You are only an episode launcher. Call the "
                    "saas_wrapper_run_browser_task tool exactly once with no arguments. "
                    "The task and inputs are already bound by the evaluation harness. "
                    "Do not solve, rewrite, guide, retry, or verify the task. "
                    "After the tool returns, report its completion status and stop."
                ),
            },
            "general": {"disable": True},
            "explore": {"disable": True},
            "title": {"disable": True},
        },
        "permission": {"*": "deny", "saas_wrapper_run_browser_task": "allow"},
        "mcp": {
            "saas_wrapper": {
                "type": "local",
                "enabled": True,
                "command": [python, "-m", "saas_bench.wrapper.server", str(episode)],
                "timeout": int((timeout + 60) * 1000),
            }
        },
    }


def actor_environment(workspace: Path, root: Path) -> dict[str, str]:
    from saas_bench.opencode.core import agent_environment

    env = agent_environment(workspace, root, int(os.environ.get("SAAS_WRAPPER_OUTER_OUTPUT_TOKENS", "1024")))
    # Match the native actor's settings. Never forward judge credentials or
    # generic cloud/service credentials to either actor process.
    if os.environ.get("SAAS_EVAL_TOKEN_SETTINGS"):
        env["SAAS_EVAL_TOKEN_SETTINGS"] = os.environ["SAAS_EVAL_TOKEN_SETTINGS"]
    for key, value in os.environ.items():
        if key.startswith(("SAAS_", "TIMEOUT_", "BROWSER_USE_", "ANONYMIZED_")):
            if not re.search(r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD)(?:_|$)", key.upper()):
                env[key] = value
    for key in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "PYTHONPATH",
        "SAAS_WRAPPER_OUTER_BASE_URL",
        "SAAS_WRAPPER_OUTER_MODEL",
        "SAAS_WRAPPER_OUTER_API_KEY",
    ):
        if key in os.environ:
            env[key] = os.environ[key]
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    # Factory reserves the parent's LLM_* for its judge in older recipes.
    # Override only the child actor environment; leave verifier fallback intact.
    for suffix in ("BASE_URL", "API_KEY"):
        value = os.environ.get("SAAS_WRAPPER_ACTOR_" + suffix)
        if value:
            env["LLM_" + suffix] = value
    env.setdefault("SAAS_WRAPPER_OUTER_API_KEY", env.get("LLM_API_KEY", "EMPTY"))
    return env


def native_process_settings() -> dict:
    """Preserve native process identity without persisting policy/judge secrets."""
    keys = {
        "HOME",
        "PATH",
        "LD_LIBRARY_PATH",
        "TMPDIR",
        "TZ",
        "LANG",
        "LC_ALL",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NVIDIA_VISIBLE_DEVICES",
        "PYTHONPATH",
        "PYTHONNOUSERSITE",
        "PYTHONDONTWRITEBYTECODE",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    }
    keys.update(k for k in os.environ if k.startswith("ENROOT_"))
    return {"cwd": str(Path.cwd()), "env": {k: os.environ[k] for k in keys if k in os.environ}}
