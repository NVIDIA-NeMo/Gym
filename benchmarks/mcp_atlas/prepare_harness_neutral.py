# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the MCP-Atlas rows for harnesses that take the task's tools over MCP (opencode.yaml, pi.yaml, ...).

The rows are ``prepare.py``'s without a tool list, which these harnesses refuse in the request. They reach the same
tools, with the catalog's descriptions and schemas, through the resources server's MCP grant, which lists only the
row's ``verifier_metadata.enabled_tools``. The prompt, claims and backend are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmarks.mcp_atlas import prepare as base


OUTPUT_FPATH = base.OUTPUT_FPATH.with_name("mcp_atlas_benchmark_harness_neutral.jsonl")


def harness_neutral(row: dict[str, Any]) -> dict[str, Any]:
    params = {key: value for key, value in row["responses_create_params"].items() if key != "tools"}
    return {**row, "responses_create_params": params}


def prepare() -> Path:
    rows = [json.loads(line) for line in base.prepare().read_text().splitlines() if line.strip()]
    with OUTPUT_FPATH.open("w") as output:
        for row in rows:
            output.write(json.dumps(harness_neutral(row), ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} tasks to {OUTPUT_FPATH}")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
