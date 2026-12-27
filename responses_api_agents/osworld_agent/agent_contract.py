# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve explicit OSWorld agent behavior contracts.

The contract separates the model-facing protocol from history selection and
gives training/evaluation profiles a semantic identity.  Sampling parameters
remain request-owned and are recorded elsewhere; this module covers Gym-owned
agent behavior only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal, Mapping

from pydantic import BaseModel, Field

from responses_api_agents.osworld_agent.adapter_agents import (
    DEFAULT_NEMOTRON_PROTOCOL_ID,
    normalize_nemotron_agent_options,
    resolve_model_protocol,
)
from responses_api_agents.osworld_agent.history_policy import HistoryPolicySpec
from responses_api_agents.osworld_agent.runner_registry import (
    DEFAULT_RUNNER_NAME,
    MODEL_PROTOCOL_RUNNER_KINDS,
    RunnerSpec,
    resolve_runner_spec,
)
from responses_api_agents.osworld_agent.trajectory import stable_id


RolloutPurpose = Literal["training", "evaluation"]
ParityMode = Literal["strict", "declared"]

_LEGACY_HISTORY_KEYS = frozenset({"max_image_history_length", "max_live_images"})
_EXPLICIT_CONTRACT_KEYS = frozenset({"history_policy", "model_protocol_id"})


@dataclass(frozen=True)
class ResolvedAgentContract:
    """One resolved, serializable Gym-owned behavior profile."""

    runner_spec: RunnerSpec
    contract: dict[str, Any]
    history_policy: HistoryPolicySpec | None
    model_protocol_id: str | None

    @property
    def agent_kwargs(self) -> dict[str, Any]:
        return self.runner_spec.agent_kwargs

    @property
    def contract_id(self) -> str:
        return str(self.contract["agent_contract_id"])


class OSWorldPolicyConfig(BaseModel):
    """Policy fields shared by the Gym server and a delegate on a prepared guest."""

    max_steps: int = 15
    max_trajectory_length: int = 3
    sleep_after_execution: float = 0.5
    max_tokens: int = 1500
    temperature: float = 1.0
    top_p: float | None = 0.9  # set to null in yaml when running a reasoning model that rejects top_p
    runner_name: str = DEFAULT_RUNNER_NAME
    action_space: str | None = None
    observation_type: str | None = None
    env_class_path: str | None = None
    agent_class_path: str | None = None
    agent_kwargs: dict[str, Any] = Field(default_factory=dict)
    # A NeMo-RL scheduler may stamp the request purpose. Keep the default
    # agent kwargs as the standalone benchmark behavior and apply only the
    # explicitly configured purpose-specific delta here. Gym never infers a
    # purpose from trajectory/token evidence. Strict parity is the default;
    # declared mode permits an explicit, recorded difference.
    agent_kwargs_by_rollout_purpose: dict[RolloutPurpose, dict[str, Any]] = Field(default_factory=dict)
    # Model wire format and history selection are independent axes. Legacy
    # max_trajectory_length / agent_kwargs.max_live_images remain accepted and
    # are normalized into the same contract at runtime.
    model_protocol_id: str | None = None
    model_protocol_id_by_rollout_purpose: dict[RolloutPurpose, str] = Field(default_factory=dict)
    history_policy: dict[str, Any] | None = None
    history_policy_by_rollout_purpose: dict[RolloutPurpose, dict[str, Any]] = Field(default_factory=dict)
    # strict: train/eval must resolve to one semantic agent contract.
    # declared: an intentional difference is allowed and both identities are
    # emitted in runtime evidence.
    agent_contract_parity_mode: ParityMode = "strict"

    def resolve_runner(self, rollout_purpose: RolloutPurpose | None = None) -> RunnerSpec:
        options = dict(self.agent_kwargs)
        if rollout_purpose is not None:
            options.update(self.agent_kwargs_by_rollout_purpose.get(rollout_purpose, {}))
        return resolve_runner_spec(
            self.runner_name,
            action_space=self.action_space,
            observation_type=self.observation_type,
            env_class_path=self.env_class_path,
            agent_class_path=self.agent_class_path,
            agent_kwargs=options,
        )

    def validate_parity(self, *, screen_size: tuple[int, int] = (1920, 1080)) -> None:
        assert_train_eval_parity(
            self.resolve("training", screen_size=screen_size),
            self.resolve("evaluation", screen_size=screen_size),
            parity_mode=self.agent_contract_parity_mode,
        )

    def resolve(
        self, rollout_purpose: RolloutPurpose | None, *, screen_size: tuple[int, int]
    ) -> ResolvedAgentContract:
        """Apply the purpose-specific overrides without mutating the configured policy."""
        history = self.history_policy
        protocol = self.model_protocol_id
        if rollout_purpose is not None:
            history = self.history_policy_by_rollout_purpose.get(rollout_purpose, history)
            protocol = self.model_protocol_id_by_rollout_purpose.get(rollout_purpose, protocol)
        return resolve_agent_contract(
            runner_spec=self.resolve_runner(rollout_purpose),
            max_steps=self.max_steps,
            max_trajectory_length=self.max_trajectory_length,
            screen_size=screen_size,
            explicit_history_policy=history,
            model_protocol_id=protocol,
            rollout_purpose=rollout_purpose,
            parity_mode=self.agent_contract_parity_mode,
        )


def _nemotron_options(agent_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Materialize every constructor option that changes adapter behavior."""

    return normalize_nemotron_agent_options(agent_kwargs)


def resolve_agent_contract(
    *,
    runner_spec: RunnerSpec,
    max_steps: int,
    max_trajectory_length: int,
    screen_size: tuple[int, int] = (1920, 1080),
    platform: str = "ubuntu",
    explicit_history_policy: Mapping[str, Any] | None,
    model_protocol_id: str | None,
    rollout_purpose: RolloutPurpose | None,
    parity_mode: ParityMode,
) -> ResolvedAgentContract:
    """Normalize legacy settings and return the exact child-agent contract."""

    agent_kwargs = dict(runner_spec.agent_kwargs)
    misplaced_contract_fields = sorted(_EXPLICIT_CONTRACT_KEYS.intersection(agent_kwargs))
    if misplaced_contract_fields:
        raise ValueError(
            "Configure OSWorld contract fields at agent config level, not inside agent_kwargs: "
            + ", ".join(misplaced_contract_fields)
        )
    history_policy: HistoryPolicySpec | None = None
    protocol_contract: dict[str, Any] | None = None

    if runner_spec.kind in MODEL_PROTOCOL_RUNNER_KINDS:
        legacy_history_fields = sorted(_LEGACY_HISTORY_KEYS.intersection(agent_kwargs))
        if explicit_history_policy is not None and legacy_history_fields:
            raise ValueError(
                "Explicit history_policy cannot be combined with legacy agent kwargs: "
                + ", ".join(legacy_history_fields)
            )
        if explicit_history_policy is None:
            keep_images = agent_kwargs.pop("max_image_history_length", max_trajectory_length)
            max_live_images = agent_kwargs.pop("max_live_images", None)
            history_policy = HistoryPolicySpec.from_legacy(
                keep_images=keep_images,
                max_live_images=max_live_images,
            )
        else:
            history_policy = HistoryPolicySpec.from_mapping(explicit_history_policy)

        protocol = resolve_model_protocol(
            model_protocol_id or runner_spec.model_protocol_id or DEFAULT_NEMOTRON_PROTOCOL_ID
        )
        agent_options = _nemotron_options(agent_kwargs)
        protocol.check_coordinate_type(agent_options["coordinate_type"])
        thinking = bool(agent_options["thinking"])
        protocol_contract = protocol.to_contract(thinking=thinking)
        resolved_protocol_id: str | None = protocol.protocol_id
    else:
        if explicit_history_policy is not None:
            raise ValueError(f"runner {runner_spec.name!r} does not support an explicit history_policy")
        if model_protocol_id is not None:
            raise ValueError(f"runner {runner_spec.name!r} does not support model_protocol_id")
        resolved_protocol_id = None
        # Other runners keep their existing behavior and parity semantics.
        # Do not echo arbitrary native-agent kwargs into evidence because a
        # custom runner may carry credentials there.
        agent_options = None

    semantic_contract: dict[str, Any] = {
        "schema_version": 1,
        "runner": {
            "name": runner_spec.name,
            "kind": runner_spec.kind,
            "action_space": runner_spec.action_space,
            "observation_type": runner_spec.observation_type,
            "agent_class_path": runner_spec.agent_class_path,
            "platform": platform,
            "screen_size": list(screen_size),
        },
        "max_steps": max_steps,
        "model_protocol": protocol_contract,
        "history_policy": history_policy.to_contract() if history_policy is not None else None,
        "agent_options": agent_options,
    }
    contract_id = stable_id("osworld-agent-contract", semantic_contract)
    contract = {
        **semantic_contract,
        "agent_contract_id": contract_id,
        # Purpose and parity describe selection/enforcement, not behavior, so
        # they intentionally do not participate in agent_contract_id.
        "rollout_purpose": rollout_purpose,
        "parity_mode": parity_mode,
    }
    return ResolvedAgentContract(
        runner_spec=replace(runner_spec, agent_kwargs=agent_kwargs),
        contract=contract,
        history_policy=history_policy,
        model_protocol_id=resolved_protocol_id,
    )


def assert_train_eval_parity(
    training: ResolvedAgentContract,
    evaluation: ResolvedAgentContract,
    *,
    parity_mode: ParityMode,
) -> None:
    """Enforce parity for shared protocol agents without changing other runners."""

    training_kind = (training.contract.get("runner") or {}).get("kind")
    evaluation_kind = (evaluation.contract.get("runner") or {}).get("kind")
    parity_is_in_scope = (
        training_kind in MODEL_PROTOCOL_RUNNER_KINDS and evaluation_kind in MODEL_PROTOCOL_RUNNER_KINDS
    )
    if parity_is_in_scope and parity_mode == "strict" and training.contract_id != evaluation.contract_id:
        raise ValueError(
            "Training/evaluation OSWorld agent contracts differ while "
            "agent_contract_parity_mode='strict': "
            f"training={training.contract_id}, evaluation={evaluation.contract_id}. "
            "Make the protocol/history/agent options equal, or set "
            "agent_contract_parity_mode='declared' for an intentional difference."
        )
