# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.metrics import compute_aggregate_metrics


class CritPtMetrics:
    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        rows = body.verify_responses
        scored = [
            row
            for row in rows
            if row.get("scored") is True
            and not row.get("_ng_failure_class")
            and not row.get("mask_sample")
            and type(row.get("reward")) in (int, float)
            and row["reward"] in (0, 1)
        ]
        public_rows = [
            {
                "_ng_task_index": row.get("_ng_task_index", index),
                "_ng_rollout_index": row.get("_ng_rollout_index", 0),
                "reward": row["reward"],
            }
            for index, row in enumerate(scored)
        ]
        if any(
            type(row[key]) is not int or not 0 <= row[key] < 2**63
            for row in public_rows
            for key in ("_ng_task_index", "_ng_rollout_index")
        ):
            raise ValueError("invalid aggregation identity")
        metrics = compute_aggregate_metrics(public_rows)
        metrics.agent_metrics.update(
            {
                "supplied_attempted": len(rows),
                "supplied_scored": len(scored),
                "supplied_failed": sum(row["reward"] == 0 for row in scored),
                "supplied_unscorable": len(rows) - len(scored),
                "accuracy_scorable": (sum(row["reward"] == 1 for row in scored) / len(scored)) if scored else None,
                "accuracy_all": (sum(row["reward"] == 1 for row in scored) / len(rows)) if rows else None,
                "accounting_scope": "supplied_rows",
                "all_attempts_known": False,
            }
        )
        metrics.key_metrics = {
            key: value
            for key, value in metrics.agent_metrics.items()
            if key.startswith(("supplied_", "accuracy_")) or key == "mean/reward"
        }
        return metrics
