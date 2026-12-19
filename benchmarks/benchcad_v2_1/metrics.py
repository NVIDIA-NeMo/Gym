# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Case-weighted scoring for BenchCAD 2.1."""

from collections import defaultdict
from statistics import mean


def aggregate(records: list[dict], *, expected: dict[str, int]) -> dict:
    """Average repeats per case first. Publish the Core headline only for complete coverage."""
    if len({row["verifier_metadata"]["split"] for row in records}) > 1:
        raise ValueError("All BenchCAD cases must belong to the same split")
    groups = defaultdict(list)
    for row in records:
        if not row["mask_sample"]:
            groups[row["task_id"]].append(row["reward"])
    # The publisher excludes a case from the provisional mean until all of its requested repeats resolve.
    values = [mean(groups[case]) for case, count in expected.items() if count and len(groups[case]) == count]
    completed = sum(map(len, groups.values()))
    metrics = {"trials/expected": sum(expected.values()), "trials/settled": completed, "cases/settled": len(values)}
    if values:
        metrics["benchcad/provisional_mean"] = mean(values)
    if values and len(values) == len(expected) and completed == len(records) == sum(expected.values()):
        metrics["mean/reward"] = mean(values)
        if len(values) == 100 and all(row["verifier_metadata"]["split"] == "core" for row in records):
            metrics["benchcad/core_mean"] = mean(values)
    return metrics
