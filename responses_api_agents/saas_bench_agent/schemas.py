# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native SaaS activation and verification wire contracts."""

from pydantic import ConfigDict, Field

from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.core import VERIFIER_ERROR
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse


class SaasBenchRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: dict[str, str]


class SaasBenchVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    task_id: str
    category_id: str
    artifacts: str
    verify_status: str
    trajectory: list[dict] = Field(default_factory=list)
    native_trajectory: list[dict] = Field(default_factory=list)
    execution_health: dict = Field(default_factory=dict)
    harness_version: str | None = None
    verifier_diagnostics: dict = Field(default_factory=dict)
    execution_error: str | None = None


class SaasBenchMetrics:
    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        rows = body.verify_responses
        valid = [r for r in rows if not r.get("mask_sample", False)]
        metrics = {
            "saas_bench/num_scored": len(valid),
            "saas_bench/num_masked": len(rows) - len(valid),
            "saas_bench/num_verifier_errors": sum(
                r.get("failure_kind") in {"saas_bench:verifier", VERIFIER_ERROR} for r in rows
            ),
        }
        health = [r["execution_health"] for r in rows if r.get("execution_health")]
        metrics["saas_bench/num_execution_health_unobserved"] = len(rows) - len(health)
        if health:
            metrics["saas_bench/tool_calls"] = sum(h["tool_calls"] for h in health)
            metrics["saas_bench/tool_errors"] = sum(h["tool_errors"] for h in health)
            metrics["saas_bench/execution_healthy_rate"] = sum(h["execution_healthy"] for h in health) / len(health)
            metrics["saas_bench/malformed_terminations"] = sum(
                h["termination"] in {"malformed_tool_call", "model_protocol_error"} for h in health
            )
            metrics["saas_bench/incomplete_tasks"] = sum(h.get("task_success") is False for h in health)
        if valid:
            metrics["saas_bench/mean_score"] = sum(r["reward"] for r in valid) / len(valid)
            metrics["saas_bench/pass_rate"] = sum(r["verify_status"] == "PASS" for r in valid) / len(valid)
            for domain in sorted({r["category_id"] for r in valid}):
                subset = [r for r in valid if r["category_id"] == domain]
                metrics[f"saas_bench/{domain}/mean_score"] = sum(r["reward"] for r in subset) / len(subset)
        return AggregateMetrics(
            agent_metrics=metrics,
            key_metrics={k: v for k, v in metrics.items() if k in {"saas_bench/mean_score", "saas_bench/pass_rate"}},
        )
