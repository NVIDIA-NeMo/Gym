# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/eval_token_settings.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/eval_token_settings.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Explicit, evaluation-only token profiles. Unselected runtimes are unchanged."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TokenSettings:
    name: str
    context_tokens: int
    output_tokens: int
    summary_output_tokens: int
    summary_max_chars: int | None
    compaction_trigger_tokens: int | None
    compaction_trigger_chars: int | None
    compact_every_n_steps: int = 25
    keep_last_items: int = 6


PROFILES = {
    "legacy": TokenSettings("legacy", 65536, 16384, 16384, 6000, None, 40000),
    "experimental": TokenSettings("experimental", 131072, 32768, 16384, None, 65536, None),
    # Explicit user-authorized approximation for hosted Astra, November 30.
    # (65536 - 8192 reserved image/template tokens) * 4 characters/token.
    "experimental_chars": TokenSettings("experimental_chars", 131072, 32768, 16384, 65536, None, 229376),
}


def settings(name: str) -> TokenSettings:
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown evaluation token settings: {name!r}") from exc


def configure_actor_environment(environ=None):
    """Apply only an explicitly selected evaluation profile before LLM creation."""
    env = os.environ if environ is None else environ
    name = env.get("SAAS_EVAL_TOKEN_SETTINGS")
    if not name:
        return None
    profile = settings(name)
    env["SAAS_LLM_MAX_TOKENS"] = str(profile.output_tokens)
    # Preserve wrapper's disabled preflight and legacy browser-use's existing
    # preflight choice. If selected, its window must match this profile.
    if env.get("SAAS_LLM_CONTEXT_WINDOW"):
        env["SAAS_LLM_CONTEXT_WINDOW"] = str(profile.context_tokens)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--harness", choices=["wrapper", "browser_use"], required=True)
    parser.add_argument("--base-config", type=Path, help="Resolved Factory YAML; materialize into a NEW output file")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    profile = settings(args.profile)
    if args.base_config:
        if not args.output or args.output.exists():
            parser.error("--base-config requires a new, nonexistent --output")
        from integrations.eval_token_config import materialize

        materialize(args.base_config, args.output, args.harness, profile)
    else:
        print(json.dumps({**asdict(profile), "harness": args.harness}, indent=2))


if __name__ == "__main__":
    main()
