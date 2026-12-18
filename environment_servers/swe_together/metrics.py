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
"""Failure-aware SWE-Together summaries, keeping missing measurements separate."""

from collections import defaultdict
from statistics import mean

from environment_servers.swe_together.evaluation import PASS_THRESHOLD


def aggregate(records: list[dict], *, planned: int, repeats: int = 2) -> dict:
    by_task = defaultdict(list)
    graded = []
    for record in records:
        if record.get("mask_sample") or record.get("judge_score") is None:
            continue
        score = float(record["judge_score"])
        graded.append(score)
        task = record["task_id"]
        by_task[task if isinstance(task, str) else task["task_id"]].append(score)
    complete = [scores for scores in by_task.values() if len(scores) == repeats]
    corrections = [r["user_correction"] for r in records if r.get("user_correction") is not None]
    coverage = [
        r["intent_coverage"]["overall_score"]
        for r in records
        if (r.get("intent_coverage") or {}).get("overall_score") is not None
    ]
    return {
        "planned": planned,
        "returned": len(records),
        "graded": len(graded),
        "masked": sum(bool(r.get("mask_sample")) for r in records),
        "excluded": sum(bool(r.get("evaluation_exclusion")) for r in records),
        "missing": max(0, planned - len(records)),
        "MeanJudge": mean(graded) if graded else None,
        "pass@1": mean(mean(s >= PASS_THRESHOLD for s in scores) for scores in by_task.values()) if by_task else None,
        "stable_solve_rate": mean(mean(scores) >= PASS_THRESHOLD for scores in complete) if complete else None,
        "pass2": mean(all(s >= PASS_THRESHOLD for s in scores) for scores in complete)
        if repeats == 2 and complete
        else None,
        "complete_tasks": len(complete),
        "user_correction": mean(corrections) if corrections else None,
        "tagged_episodes": len(corrections),
        "intent_coverage": mean(coverage) if coverage else None,
        "coverage_episodes": len(coverage),
        "upstream_compatibility_mean_zero_filled": sum(graded) / planned if planned else None,
    }
