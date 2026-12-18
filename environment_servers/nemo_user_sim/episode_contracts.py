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

"""Episode contracts owned by the NeMo UserSim Environment Server."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nemo_gym.core import BaseEpisodeRequest, BaseEpisodeResponse, EpisodeFailure, validate_failure_kind
from nemo_gym.trajectory import AgentObservationBundle
from resources_servers.nemo_user_sim.episode_contracts import (
    USERSIM_EPISODE_PROTOCOL,
    UserSimInvocation,
    UserSimSimulationResult,
    UserSimTaskInput,
    UserSimVerification,
)


class UserSimEpisodeResult(BaseModel):
    """Successful UserSim episode output."""

    model_config = ConfigDict(extra="forbid")

    reward: float
    mask_sample: bool = False
    failure_kind: str | None = None
    failure_reason: str | None = None
    reward_components: dict[str, float]
    verification: UserSimVerification
    usersim_result: UserSimSimulationResult
    invocations: list[UserSimInvocation]
    # Gym's trajectory builder uses these session observations to link captured model calls to the assistant's turns.
    ng_agent_observations: AgentObservationBundle | None = Field(default=None, exclude_if=lambda value: value is None)
    episode_interaction_protocol: str = USERSIM_EPISODE_PROTOCOL

    @field_validator("failure_kind")
    @classmethod
    def validate_shared_failure_kind(cls, value: str | None) -> str | None:
        """Apply Gym's shared registered-or-namespaced failure-kind validation."""
        return validate_failure_kind(value)

    @classmethod
    def from_verification(
        cls,
        *,
        verification: UserSimVerification,
        usersim_result: UserSimSimulationResult,
        invocations: list[UserSimInvocation],
        agent_observations: AgentObservationBundle | None = None,
    ) -> Self:
        """Project verifier scoring fields onto Gym's persisted episode-result contract."""
        return cls(
            reward=verification.reward,
            mask_sample=verification.mask_sample,
            failure_kind=verification.failure_kind,
            failure_reason=verification.failure_reason,
            reward_components=verification.reward_components,
            verification=verification.model_copy(update={"usersim_result": None}),
            usersim_result=usersim_result,
            invocations=invocations,
            ng_agent_observations=agent_observations,
        )


class UserSimEpisodeFailure(EpisodeFailure):
    """Use the shared episode failure-stage vocabulary."""


class UserSimEpisodeRequest(BaseEpisodeRequest[UserSimTaskInput]):
    """Request for the UserSim episode protocol."""


class UserSimEpisodeResponse(BaseEpisodeResponse[UserSimEpisodeResult]):
    """Response for the UserSim episode protocol."""

    failure: UserSimEpisodeFailure | None = None
