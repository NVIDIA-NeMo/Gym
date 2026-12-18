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

"""Shared failure record for evaluation collectors and other run owners."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.core.failure_kinds import AGENT_REQUEST_FAILED, ENVIRONMENT_SERVER_FAILED
from nemo_gym.core.failure_records import EpisodeFailure


class RolloutFailureRecord(BaseModel):
    """Associate one observed failure with a run and an episode attempt.

    ``source`` identifies who reported the failure, not where it happened: ``collector`` is rollout collection
    recording what it observed, and the failure's own events carry the causal ``FailureBoundary`` (a collector
    record can name a model, agent or ``collection`` boundary). ``delivery`` describes the
    collector's evidence about delivery to the Environment Server: ``not_sent``
    requires evidence that the request was not sent, ``possibly_delivered`` covers
    an uncertain outcome, and ``delivered`` means delivery was established. It
    does not promise exactly-once execution or authorize transport replay. A
    failure reported by the Environment Server requires ``delivery="delivered"``.

    The nested failure uses the wire contract, not a second set of reason/stage
    fields. Protocol-specific diagnostics, partial responses, and training data
    belong outside this record. No reward is inferred from a failure. Persistence,
    conversion from legacy markers, and retry budgets belong to the caller.

    ``schema_version`` identifies the entire saved record, including nested
    contracts. Missing versions are treated as version 1 for pre-version records.
    Changes that older readers cannot parse (including added fields) require a
    version bump. Readers reject unsupported versions and unknown fields; callers
    must report an incompatible record or explicitly migrate it, never silently
    drop fields or reinterpret it as a completed rollout.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    episode_id: EpisodeId
    run_id: str = Field(min_length=1)
    source: Literal["environment", "collector"]
    delivery: Literal["not_sent", "possibly_delivered", "delivered"]
    failure: EpisodeFailure
    http_status: int | None = Field(default=None, ge=100, le=599)
    exception_type: str | None = Field(default=None, max_length=2000)

    @property
    def sidecar_failure_class(self) -> str:
        """Route unclassified failures without inventing a canonical failure kind."""
        return self.failure.failure_kind or (
            ENVIRONMENT_SERVER_FAILED if self.source == "environment" else AGENT_REQUEST_FAILED
        )

    @model_validator(mode="after")
    def validate_delivery(self) -> Self:
        """Require established delivery for failures reported by the environment."""
        if self.source == "environment" and self.delivery != "delivered":
            raise ValueError("An environment-reported failure requires delivery='delivered'")
        return self


# The name before the failure-boundary design called this the persistence envelope; kept for existing imports.
RolloutFailure = RolloutFailureRecord


class InvalidRolloutResult(ValueError):
    """An agent returned a body that cannot represent a completed result."""


class StaleRolloutResult(InvalidRolloutResult):
    """A response from another attempt may be transient after a transport retry."""
