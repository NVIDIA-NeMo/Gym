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
"""Opt-in configuration for partial-rollout checkpointing."""

from collections.abc import Mapping
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self


CHECKPOINT_BLOCK = "checkpoint"


class CheckpointSettings(BaseModel):
    """Global ``checkpoint:`` block.

    Checkpointing is off unless ``enabled`` is true.
    When it is off, no participant is installed and servers keep no checkpoint bookkeeping.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    control_auth_token: Optional[str] = Field(
        default=None,
        description="Bearer token required on every /ng-control/v1/checkpoint route.",
    )
    lease_grace_seconds: float = Field(
        default=600.0,
        gt=0,
        description="How long past a control call's deadline a participant stays closed without hearing from "
        "the controller before it resumes on its own.",
    )
    state_dir: Optional[str] = Field(
        default=None,
        description="Directory where servers record external state their checkpoints keep, such as sandbox "
        "snapshots, so a later release can delete it, in this process or after a crash. It belongs to one job and "
        "its restarts: two jobs that run at the same time must each have their own (put the job's ID in the path), "
        "because jobs that share one delete each other's snapshots at their releases. It must be on a filesystem "
        "every restart of the server can read, outside anything the controller deletes, and the same across "
        "restarts. Its flock must hold across every node that runs the server: on Lustre, mount with -o flock, "
        "since localflock only holds within one node. Required by servers that checkpoint sandboxes.",
    )

    @model_validator(mode="after")
    def require_token_when_enabled(self) -> Self:
        if self.enabled and not self.control_auth_token:
            raise ValueError("checkpoint.control_auth_token is required when checkpoint.enabled is true")
        return self


def checkpoint_settings(global_config: Any) -> Optional[CheckpointSettings]:
    """Return enabled checkpoint settings, or ``None`` when checkpointing is off."""
    if not isinstance(global_config, (Mapping, DictConfig)):
        return None
    block = global_config.get(CHECKPOINT_BLOCK)
    if block is None:
        return None
    if isinstance(block, DictConfig):
        block = OmegaConf.to_container(block, resolve=True)
    settings = CheckpointSettings.model_validate(block)
    return settings if settings.enabled else None
