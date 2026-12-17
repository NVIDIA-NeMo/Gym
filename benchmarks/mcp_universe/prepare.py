# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the MCP-Universe financial_analysis tasks (40) as Gym benchmark rows.

Source: SalesforceAIResearch/MCP-Universe @ 0df6c42717f2a618d34f5b271efd05be462b9e4d
(mcpuniverse/benchmark/configs/mcpuniverse/financial_analysis/*.json), Apache-2.0.

Each task's question is followed by the output-format prompt the upstream base agent appends
(mcpuniverse/agent/base.py OUTPUT_FORMAT_PROMPT). The 25 yfinance evaluator configs, the task's
MCP servers and its category stay in verifier_metadata; they never enter the prompt.
"""

from __future__ import annotations

import io
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

from resources_servers.mcp_universe.tool_schemas import tools_for_servers


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "financial_analysis.jsonl"

REVISION = "0df6c42717f2a618d34f5b271efd05be462b9e4d"  # pragma: allowlist secret (public source revision)
ARCHIVE_URL = f"https://github.com/SalesforceAIResearch/MCP-Universe/archive/{REVISION}.tar.gz"
TASK_DIR = f"MCP-Universe-{REVISION}/mcpuniverse/benchmark/configs/mcpuniverse/financial_analysis/"
DOMAIN = "financial_analysis"
EXPECTED_TASKS = 40

OUTPUT_FORMAT_PROMPT = """
The final answer should follow this JSON format:
{output_format}

You must respond with valid JSON only, with no triple backticks. No markdown formatting.
No extra text. Do not wrap in ```json code fences. Property names must be enclosed in double quotes.
""".strip()


def _prompt(task: dict[str, Any]) -> str:
    question = task["question"]
    output_format = task.get("output_format")
    if not output_format:
        return question
    return question + "\n\n" + OUTPUT_FORMAT_PROMPT.format(output_format=json.dumps(output_format, indent=2))


def load_tasks(archive_url: str = ARCHIVE_URL) -> list[tuple[str, dict[str, Any]]]:
    """Read the financial_analysis task files from the pinned upstream archive."""
    with urllib.request.urlopen(archive_url) as response:
        archive = response.read()
    tasks = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.startswith(TASK_DIR) or not member.name.endswith(".json"):
                continue
            handle = tar.extractfile(member)
            assert handle is not None
            tasks.append((Path(member.name).name, json.load(handle)))
    tasks.sort(key=lambda pair: pair[0])
    if len(tasks) != EXPECTED_TASKS:
        raise ValueError(f"expected {EXPECTED_TASKS} financial_analysis tasks, found {len(tasks)}")
    return tasks


def build_rows(tasks: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for name, task in tasks:
        servers = task.get("mcp_servers", [])
        rows.append(
            {
                "responses_create_params": {
                    "input": [{"role": "user", "content": _prompt(task)}],
                    "tools": tools_for_servers(servers),
                },
                "verifier_metadata": {
                    "task_id": f"{DOMAIN}/{name}",
                    "domain": DOMAIN,
                    "category": task.get("category"),
                    "mcp_servers": servers,
                    "use_specified_server": task.get("use_specified_server", True),
                    "evaluators": task.get("evaluators", []),
                },
            }
        )
    return rows


def prepare(output_path: Path = OUTPUT_FPATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows(load_tasks())
    with output_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_path


if __name__ == "__main__":
    print(prepare())
