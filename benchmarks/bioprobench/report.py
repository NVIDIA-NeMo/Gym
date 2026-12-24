# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate one BioProBench taskset's Harbor rollout metrics."""

import argparse
import json
from pathlib import Path

from benchmarks.bioprobench.prepare import TASK_TYPES, TaskType


def summarize(rollouts: list[dict], task_type: TaskType) -> dict[str, int | float]:
    """Compute source-style metrics over parsed rollouts, with parse and mask counts."""
    unmasked = [row for row in rollouts if not row.get("mask_sample")]
    metrics = [row.get("verifier_rewards") or {} for row in unmasked]
    verified = [row for row in metrics if "parsed" in row]
    parsed = [row for row in verified if row["parsed"]]
    report: dict[str, int | float] = {
        "rollouts": len(rollouts),
        "masked": len(rollouts) - len(unmasked),
        "verifier_failures": len(unmasked) - len(verified),
        "parse_failures": len(verified) - len(parsed),
        "scored": len(parsed),
    }
    if not parsed:
        return report
    accuracy = sum(row["reward"] for row in parsed) / len(parsed)
    if task_type == "ORD":
        concordant = sum(row["concordant_pairs"] for row in parsed)
        discordant = sum(row["discordant_pairs"] for row in parsed)
        report["exact_match"] = accuracy
        report["kendall_tau"] = (concordant - discordant) / (concordant + discordant) if concordant + discordant else 0
    elif task_type == "PQA":
        report["accuracy"] = accuracy
        report["brier_score"] = sum(row["brier"] for row in parsed) / len(parsed)
    else:
        tp = sum(row["true_positive"] for row in parsed)
        fp = sum(row["false_positive"] for row in parsed)
        fn = sum(row["false_negative"] for row in parsed)
        report["accuracy"] = accuracy
        report["precision"] = tp / (tp + fp) if tp + fp else 0
        report["recall"] = tp / (tp + fn) if tp + fn else 0
        report["f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_type", choices=TASK_TYPES)
    parser.add_argument("rollouts", type=Path)
    args = parser.parse_args()
    with args.rollouts.open(encoding="utf-8") as file:
        print(json.dumps(summarize([json.loads(line) for line in file if line.strip()], args.task_type), indent=2))
