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

from __future__ import annotations

from pathlib import Path

from pydantic import ConfigDict, Field, field_validator, model_validator

from nemo_gym.agents import BaseResponsesAPIAgentConfig
from nemo_gym.config import BenchmarkDatasetConfig, DatasetConfig, ModelServerRef, ResourcesServerRef
from responses_api_agents.nooa_agent.invocation import (
    NOOAInvocationAdapter as NOOAInvocationAdapter,
)
from responses_api_agents.nooa_agent.invocation import (
    NOOAInvocationConfig as NOOAInvocationConfig,
)
from responses_api_agents.nooa_agent.invocation import (
    NOOAOpenSandboxConfig as NOOAOpenSandboxConfig,
)
from responses_api_agents.nooa_agent.invocation import (
    NOOASandboxConfig as NOOASandboxConfig,
)
from responses_api_agents.nooa_agent.invocation import (
    load_agent_class as load_agent_class,
)
from responses_api_agents.nooa_agent.invocation import (
    load_invocation_adapter as load_invocation_adapter,
)
from responses_api_agents.nooa_agent.invocation import (
    validate_invocation as validate_invocation,
)


class NOOAAgentConfig(BaseResponsesAPIAgentConfig):
    """Gym server configuration for the NOOA adapter."""

    model_config = ConfigDict(extra="forbid")

    resources_server: ResourcesServerRef | None = Field(
        default=None,
        description="Dataset/schema discovery metadata; runtime access comes from environment session grants.",
    )
    model_server: ModelServerRef
    datasets: list[DatasetConfig | BenchmarkDatasetConfig] | None = Field(
        default=None,
        description="Rows rollout collection reads for this agent, such as a Harbor taskset's; this server does not.",
    )
    runtime_wheelhouse: Path | None = Field(
        default=None,
        description="Controller-prepared offline runtime bundle; when set, task setup uses no package-network access.",
    )
    runtime_wheelhouse_required: bool = Field(
        default=False, description="Require an explicitly prepared offline runtime before starting this agent."
    )
    nooa: NOOAInvocationConfig
    max_policy_calls: int | None = Field(
        default=None, gt=0, description="Optional shared model-call limit per rollout; null disables the limit."
    )
    context_window: int | None = Field(
        default=None, gt=0, description="Known policy context window used by NOOA's context planner."
    )

    sandbox_runner_timeout_seconds: float = Field(
        default=21420,
        gt=0,
        allow_inf_nan=False,
        description="Finite sandbox worker ceiling in seconds; separate from the environment's episode timeout.",
    )
    session_close_timeout_seconds: float = Field(
        default=30,
        gt=0,
        allow_inf_nan=False,
        description="Budget in seconds for each sandbox close phase and for joining the remaining activation.",
    )

    # Window-level RL: /run takes `episode_id` and `after` and returns the next closed
    # window (see README). Needs the resources server routes /seed_session, /submission_hash
    # and /grade_submission.
    window_rl: bool = False
    # Window RL: the whole episode's budget in seconds (episode end reason `run_timeout`).
    window_episode_timeout_secs: float = Field(default=2100, gt=0)
    # Directory with one JSON file per window-RL episode; None keeps episodes in memory only.
    episode_registry_dir: str | None = None
    # Window reward = change in file value + window_level_weight * value of the new file
    # (0: change only). The level part needs window_level_min_turns turns in the window and
    # is paid for at most window_level_max_windows windows per episode (anti-farming).
    # Carry-over: at the trainer job's last checkpoint (/end_all) a running episode is not ended
    # but left paused; the next job's server restarts its worker from the saved NOOA snapshot
    # and relay state, in the same workspace, when the trainer re-polls it. At most
    # max_carry_overs times per episode; after that /end_all ends it as before (link_end).
    carry_over_episodes: bool = False
    max_carry_overs: int = Field(default=3, ge=0)
    window_level_weight: float = Field(default=0.0, ge=0)
    window_level_min_turns: int = Field(default=5, ge=1)
    window_level_max_windows: int = Field(default=8, ge=0)

    @field_validator("runtime_wheelhouse")
    @classmethod
    def normalize_runtime_wheelhouse(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        expanded = value.expanduser()
        if not expanded.is_absolute():
            raise ValueError(
                "runtime_wheelhouse must be an absolute path (or ~/path); relative server paths are ambiguous"
            )
        return expanded.resolve()

    @model_validator(mode="after")
    def validate_window_rl(self) -> NOOAAgentConfig:
        if self.nooa.sandbox is not None and not self.window_rl:
            raise ValueError("nooa.sandbox (a local sandbox) is used only with window_rl: true")
        if self.window_rl and self.resources_server is None:
            raise ValueError("window_rl needs a resources_server (it seeds, hashes and grades the episode)")
        return self

    @model_validator(mode="after")
    def require_prepared_runtime(self) -> NOOAAgentConfig:
        if self.runtime_wheelhouse_required and self.runtime_wheelhouse is None:
            raise ValueError(
                "This recipe requires an offline NOOA runtime. Set NOOA_SWE_RUNTIME_WHEELHOUSE to an absolute "
                "bundle path and prepare it with python -m responses_api_agents.nooa_agent.offline_runtime "
                "--output PATH --target x86_64/gnu before starting servers."
            )
        return self
