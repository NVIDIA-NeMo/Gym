# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request, trajectory, result and aggregate metrics at the OSWorld HTTP boundary."""

from typing import Any, Dict, List, Literal, Mapping, Optional

from pydantic import ConfigDict, model_validator

from nemo_gym.core import NeMoGymResponse
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse
from responses_api_agents.osworld_agent.rollout_outcome import LEGACY_RUNTIME_ADMISSION_POLICY_ID


class OSWorldRunRequest(BaseRunRequest):
    """Per-task request. ``verifier_metadata`` holds the OSWorld task spec."""

    model_config = ConfigDict(extra="allow")
    # Keep this scheduler contract at the OSWorld HTTP boundary. Adding it to
    # BaseRunRequest changes every Gym server's serialized request shape, while
    # the metadata carrier below already survives generic /run schemas.
    rollout_purpose: Optional[Literal["training", "evaluation"]] = None


class OSWorldAgentResponse(NeMoGymResponse):
    """OSWorld response plus universal trajectory and optional exact evidence."""

    model_config = ConfigDict(extra="allow")

    media_assets: Optional[Dict[str, Dict[str, Any]]] = None
    completion_evidence: Optional[List[Dict[str, Any]]] = None
    final_policy_decision: Optional[Dict[str, Any]] = None
    lineage_deltas: Optional[List[Dict[str, Any]]] = None
    chunk_records: Optional[List[Dict[str, Any]]] = None
    boundary_events: Optional[List[Dict[str, Any]]] = None
    guard_records: Optional[List[Dict[str, Any]]] = None
    trajectory_contract: Optional[Dict[str, Any]] = None
    trajectory_transitions: Optional[List[Dict[str, Any]]] = None
    trajectory_model_calls: Optional[List[Dict[str, Any]]] = None
    model_call_summaries: Optional[List[Dict[str, Any]]] = None
    model_call_metadata: Optional[List[Dict[str, Any]]] = None
    context_compaction_contract: Optional[Dict[str, Any]] = None
    agent_contract: Optional[Dict[str, Any]] = None


class OSWorldVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    response: OSWorldAgentResponse
    horizon_reached: bool = False
    evaluation_completed: bool = True
    runtime_eligible: bool = True
    runtime_admission_reason: str = "legacy_runtime_valid"
    runtime_admission_policy_id: str = LEGACY_RUNTIME_ADMISSION_POLICY_ID
    # Backward-compatible mirror of runtime admission. Exact-trace and loss
    # admission remain the training consumer's responsibility.
    mask_sample: bool = False

    @model_validator(mode="after")
    def validate_runtime_admission(self) -> "OSWorldVerifyResponse":
        if self.mask_sample == self.runtime_eligible:
            raise ValueError("mask_sample must equal not runtime_eligible")
        if self.runtime_eligible and not self.evaluation_completed:
            raise ValueError("runtime-eligible response requires completed evaluation")
        for field_name in ("runtime_admission_reason", "runtime_admission_policy_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        return self


class OSWorldMetrics:
    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Report binary and raw scores for the shared aggregator's measured subset.

        Masked samples are counted by Gym's shared ``coverage/*`` metrics before
        this hook runs, not by an OSWorld-specific counter over filtered input.
        """

        rollouts = [rollout for task in tasks for rollout in task]
        raw_scores: List[float] = []
        for rollout in rollouts:
            metadata = rollout.get("verifier_metadata")
            if not isinstance(metadata, Mapping):
                metadata = {}
            score = metadata.get("osworld_score", rollout.get("reward", 0.0))
            try:
                raw_scores.append(float(score or 0.0))
            except (TypeError, ValueError):
                raw_scores.append(0.0)

        count = len(raw_scores)
        binary_successes = sum(score >= 1.0 for score in raw_scores)
        raw_reward = sum(raw_scores)
        return {
            "osworld/scored_rollout_count": count,
            "osworld/binary_success_count": binary_successes,
            "osworld/binary_success_rate": 100.0 * binary_successes / count if count else 0.0,
            "osworld/raw_reward_sum": raw_reward,
            "osworld/raw_reward_rate": 100.0 * raw_reward / count if count else 0.0,
        }

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        metrics = super().get_key_metrics(agent_metrics)
        for key in ("osworld/binary_success_rate", "osworld/raw_reward_rate"):
            if key in agent_metrics:
                metrics[key] = agent_metrics[key]
        return metrics
