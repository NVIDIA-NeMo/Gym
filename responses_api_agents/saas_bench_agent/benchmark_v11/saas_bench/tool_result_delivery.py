# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/tool_result_delivery.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/tool_result_delivery.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Instance-scoped one-time detail delivery for the bundled browser read tools."""

from __future__ import annotations

import hashlib
import json
import os
from functools import wraps
from pathlib import Path


READ_TOOLS = ("find_elements", "search_page")


def install(tools, result_dir):
    """Control only the existing ActionResult flag; never edit the shared SDK."""
    value = os.environ.get("SAAS_EVAL_TOOL_RESULT_ONCE")
    if value is None:
        return None
    if value.lower() not in {"true", "false"}:
        raise ValueError("SAAS_EVAL_TOOL_RESULT_ONCE must be true or false")
    enabled = value.lower() == "true"
    previous = getattr(tools, "_saas_tool_delivery", None)
    if previous is not None:
        if previous["include_extracted_content_only_once"] != enabled:
            raise ValueError("Cannot change tool-result delivery inside an actor")
        return previous
    actions = tools.registry.registry.actions
    if not all(name in actions for name in READ_TOOLS):
        raise ValueError("Expected the qualified find_elements/search_page registry")
    directory = Path(result_dir)
    directory.mkdir(parents=True, exist_ok=True)
    receipt = {
        "include_extracted_content_only_once": enabled,
        "tools": list(READ_TOOLS),
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "per_tools_instance",
        "other_result_fields_unchanged": True,
    }

    def wrap(name, original):
        @wraps(original)
        async def call(*args, **kwargs):
            result = await original(*args, **kwargs)
            from browser_use.agent.views import ActionResult

            if not isinstance(result, ActionResult):
                raise TypeError("Qualified browser read tool returned an unexpected result type")
            updated = result.model_copy(update={"include_extracted_content_only_once": enabled})
            with (directory / "tool_result_delivery_events.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "tool": name,
                            "include_extracted_content_only_once": enabled,
                            "detail_characters": len(result.extracted_content or ""),
                            "detail_sha256": hashlib.sha256((result.extracted_content or "").encode()).hexdigest(),
                            "memory_characters": len(result.long_term_memory or ""),
                        }
                    )
                    + "\n"
                )
            return updated

        return call

    for name in READ_TOOLS:
        actions[name].function = wrap(name, actions[name].function)
    tools._saas_tool_delivery = receipt
    (directory / "tool_result_delivery.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
