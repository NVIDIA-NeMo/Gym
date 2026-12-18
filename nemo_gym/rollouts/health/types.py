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

"""Data contracts shared by rollout-health checks and orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.config.global_config import (
    ROLLOUT_ID_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
)
from nemo_gym.core.failure_kinds import FAILURE_KINDS
from nemo_gym.rollouts.health.timeouts import RolloutTiming


TASK_INDEX_KEY = TASK_INDEX_KEY_NAME
ROLLOUT_INDEX_KEY = ROLLOUT_INDEX_KEY_NAME
ROLLOUT_ID_KEY = ROLLOUT_ID_KEY_NAME

Verdict = Literal["healthy", "unhealthy", "unobserved"]
# Where each limit a summary was judged by came from: the run's config, the run's own earlier summary, or an
# explicit override when it was rechecked.
LimitsSource = Literal["config", "persisted", "override"]


class RunHealthLimits(BaseModel):
    """The run-level failure limits, as a share of expected rollouts; ``None`` is no limit, the default."""

    model_config = ConfigDict(frozen=True)

    max_not_final_failure_fraction: float | None = Field(default=None, ge=0, le=1)
    max_final_failure_fraction: float | None = Field(default=None, ge=0, le=1)

    def summary(self, source: LimitsSource | Mapping[str, LimitsSource]) -> dict[str, Any]:
        """The limits as written to ``quality_summary.json``, so the verdict can be reproduced.

        ``source`` maps each limit to where it came from; a single source applies to every limit.
        """
        sources = {name: source if isinstance(source, str) else source[name] for name in type(self).model_fields}
        return {**self.model_dump(), "source": sources}


class RunHealthConfig(BaseModel):
    """The health-check settings every command that judges a run shares: one place for names and defaults."""

    health_check_max_not_final_failure_fraction: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Run health is unhealthy when not final (retryable) failures reach this share of expected rollouts. "
            "Unset by default: no limit."
        ),
    )
    health_check_max_final_failure_fraction: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Run health is unhealthy when final (not retried) failures reach this share of expected rollouts. "
            "Unset by default: no limit."
        ),
    )

    @property
    def run_health_limits(self) -> RunHealthLimits:
        return RunHealthLimits(
            max_not_final_failure_fraction=self.health_check_max_not_final_failure_fraction,
            max_final_failure_fraction=self.health_check_max_final_failure_fraction,
        )


class CheckScope(str, Enum):
    ROLLOUT = "rollout"
    TASK = "task"
    RUN = "run"


class CheckSubject(str, Enum):
    CHECK_EXECUTION = "check_execution"
    RECORD = "record"
    ROLLOUT = "rollout"
    AGENT_TURN = "agent_turn"
    MODEL_CALL = "model_call"
    TRAJECTORY_CAPTURE = "trajectory_capture"
    TASK = "task"
    RUN = "run"


class CheckInput(str, Enum):
    """Persisted or derived evidence required to evaluate a check."""

    # One parsed object from a rollout JSONL file.
    RECORD = "record"
    # The canonical TrajectoryRecord persisted under the rollout's ng_trajectory key.
    TRAJECTORY = "trajectory"
    # Canonical TrajectoryTurn objects from TrajectoryRecord.turns.
    AGENT_TURNS = "agent_turns"
    # Canonical model calls joined in memory to explicit TrajectoryTurn references.
    BOUND_CALLS = "bound_calls"
    # Canonical model calls joined to explicit AgentInvocation or TrajectoryTurn references.
    OWNED_MODEL_CALLS = "owned_model_calls"
    # Canonical model calls as captured, whether or not anything references them.
    # A call that failed carries no response id, so it can never be bound.
    OBSERVED_MODEL_CALLS = "observed_model_calls"
    # Runner-derived rollout verdicts grouped by task for task-level reduction.
    REPEAT_VERDICTS = "repeat_verdicts"
    # Runner-derived RolloutDigest objects grouped by task for task-level reduction.
    REPEAT_DIGESTS = "repeat_digests"
    # The run accounting: the _materialized_inputs.jsonl inventory, the _failures.jsonl sidecar and the identities
    # of the saved records, which a stopped run still holds in memory.
    RUN_ACCOUNTING = "run_accounting"


CALL_BINDING_INPUTS = frozenset({CheckInput.BOUND_CALLS, CheckInput.OWNED_MODEL_CALLS})


class CheckSpec(BaseModel):
    """Stable, self-describing health-check contract."""

    model_config = ConfigDict(frozen=True)

    id: str
    evaluation_scope: CheckScope
    subject: CheckSubject
    reads: frozenset[CheckInput]

    @field_validator("reads")
    @classmethod
    def _require_one_call_binding_view(cls, reads: frozenset[CheckInput]) -> frozenset[CheckInput]:
        if len(reads & CALL_BINDING_INPUTS) > 1:
            raise ValueError("a health check cannot read both turn-bound and invocation-owned call bindings")
        return reads


class Finding(BaseModel):
    """Evidence emitted by a check. Checks never emit verdicts."""

    check: str
    subject: dict[str, int | str]
    locator: dict[str, int | str] | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class RolloutDigest(BaseModel):
    task_index: int | str
    rollout_index: int | str
    # Multi-stage drivers (e.g. gdpval) persist one row per (task, rollout) per stage.
    stage_index: int | str | None = None
    rollout_id: str
    verdict: Verdict
    findings: list[Finding]
    unobserved: list[str]
    capture_observed: bool
    policy_calls_observed: bool = False
    model_calls: int = 0
    successful_model_calls: int = 0
    # The response gate's population: call ids of the verified successful raw responses bound to agent turns and
    # of the faulted ones among them; None when the rollout's call scope or a bound call's evidence is not verified.
    responses: dict[str, list[str]] | None = None
    upstream_recovery_observations: dict[str, int] | None = None
    model_call_errors: int = 0
    model_call_errors_usage_unknown: int = 0
    errors_by_status: dict[str, int] = Field(default_factory=dict)
    ended_on_error: bool = False
    # The row's own `verification_skipped` when written as a boolean, else None (absent is not False).
    verification_skipped: bool | None = None
    # Whether a sub-step of the row's `step_usage` (scicode_agent) has status `context_window_exceeded`, a
    # signal, not proof of input clipping; None when the row has no well-formed `step_usage`.
    context_window_exceeded: bool | None = None
    # The failure kind in the rollout's agent outcome: a registered kind or "unknown", as `AgentOutcome` accepts.
    # None when its response states none or a malformed one.
    agent_outcome_kind: str | None = None
    duplicated_calls: int = 0
    transcript_prompt_tokens: int = 0
    transcript_completion_tokens: int = 0
    capture_prompt_tokens: int = 0
    capture_completion_tokens: int = 0
    # The record carries a numeric reward and is not masked, as the rollout store's `measured` count reads it.
    scored: bool = False
    # What this rollout contributes to `run.stats.timeouts`.
    timing: RolloutTiming | None = None

    @field_validator("agent_outcome_kind")
    @classmethod
    def require_registered_kind(cls, value: str | None) -> str | None:
        """Accept only what an agent outcome can state: a kind of the shared vocabulary, or an undetermined cause."""
        if value is not None and value != "unknown" and value not in FAILURE_KINDS:
            raise ValueError(f"Unregistered failure kind: {value}")
        return value


class HealthCheckResult(BaseModel):
    summary: dict[str, Any]
    rollouts: list[RolloutDigest]
    summary_path: Path
    verdicts_path: Path


@dataclass(frozen=True, slots=True)
class _LineSlice:
    path: str
    offset: int
    length: int
    ordinal: int
    source_index: int
    line_number: int
    file_identity: tuple[int, int]
    expected_identity: tuple[str | None, str, int] | None = None
    legacy_attempt_index: int | None = None


@dataclass(frozen=True, slots=True)
class _WorkerInput:
    line: _LineSlice
    ignored_checks: frozenset[str]
    # The run's capture dirs, to read requests that rows only reference.
    capture_dirs: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class _AgentStep:
    locator: dict[str, int | str]
    has_message: bool
    has_tool_calls: bool
    model_call_refs: tuple[str, ...]

    @property
    def has_model_activity(self) -> bool:
        return self.has_message or self.has_tool_calls or bool(self.model_call_refs)


@dataclass(frozen=True, slots=True)
class _CallBindings:
    references: tuple[str, ...]
    matched_calls: tuple[dict[str, Any], ...]
    missing_references: tuple[str, ...]
    duplicated_references: tuple[tuple[str, int], ...]
    # What each reference resolved to, by `_call_reference_signature`: one call, none, or several.
    resolutions: Mapping[tuple[str, str, str, str], tuple[dict[str, Any], ...]] = field(default_factory=dict)

    @property
    def observed(self) -> bool:
        return bool(self.references)

    @property
    def complete(self) -> bool:
        return self.observed and not self.missing_references and not self.duplicated_references


@dataclass(frozen=True, slots=True)
class _TaskRepeat:
    rollout_index: int | str
    verdict: Verdict
    policy_calls_observed: bool
    successful_model_calls: int


# Names that moved to other modules stay importable from here until their removal release; see nemo_gym/_moved_paths.py.
__getattr__ = moved_names_getattr(__name__)
