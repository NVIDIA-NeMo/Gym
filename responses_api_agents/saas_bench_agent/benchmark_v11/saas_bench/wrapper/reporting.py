# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/reporting.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/reporting.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wrapper metrics admit native receipts only; missing/errors remain null."""

import json
from pathlib import Path

from saas_bench.wrapper import HARNESS_VERSION
from saas_bench.wrapper.core import scoreable, write_json


def generate_outputs(result_dir: Path, tasks: list[dict], run_meta: dict, max_steps: int) -> tuple[Path, Path]:
    records = []
    for task in tasks:
        for run in range(run_meta.get("run_start", 0), run_meta.get("run_start", 0) + run_meta["runs"]):
            base = result_dir / f"{task['task_id']}_r{run}"

            def load(suffix):
                try:
                    return json.loads(Path(str(base) + suffix).read_text())
                except (OSError, ValueError):
                    return {}

            actor, verify = load(".json"), load("_verify.json")
            valid = scoreable(actor, verify)
            records.append(
                {
                    "task_id": task["task_id"],
                    "run_idx": run,
                    "score": verify["score"] if valid else None,
                    "masked": not valid,
                    "error": verify.get("error") or actor.get("error"),
                    "full_pass": valid and verify["score"] == 1.0,
                }
            )
    scores = [r["score"] for r in records if not r["masked"]]
    summary = {
        "harness": "wrapper",
        "harness_version": HARNESS_VERSION,
        "run_meta": run_meta,
        "max_steps": max_steps,
        "expected_samples": len(records),
        "scored_samples": len(scores),
        "masked_samples": len(records) - len(scores),
        "mean_score_percent": 100 * sum(scores) / len(scores) if scores else None,
        "fully_passed": sum(r["full_pass"] for r in records),
        "records": records,
    }
    summary_path, report_path = result_dir / "summary.json", result_dir / "report.md"
    write_json(summary_path, summary)
    report_path.write_text(
        f"# OpenCode + browser-use MCP agent evaluation\n\nScored: {len(scores)}/{len(records)}. "
        f"Masked: {len(records) - len(scores)}.\n\n"
        f"Mean partial-credit score (%): {summary['mean_score_percent']}. "
        f"Full passes: {summary['fully_passed']}.\n\n"
        "OpenCode launches; Browser-Use owns decisions/history/compaction; "
        "native verification owns scores. No best-of selection or verifier-feedback repair.\n"
    )
    return summary_path, report_path
