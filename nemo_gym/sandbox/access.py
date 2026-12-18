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

"""Serializable access to an owner-managed sandbox."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class DirectSandboxConnection(BaseModel):
    """Reconnect through a named top-level sandbox-provider configuration."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["direct"] = "direct"
    provider_config_ref: str
    descriptor: dict[str, JsonValue]


# TODO: Add a sandbox-server connection after that server and its lease contract exist.


class SandboxAccess(BaseModel):
    """Describe borrower access to an owner-managed sandbox."""

    model_config = ConfigDict(extra="forbid")

    connection: DirectSandboxConnection
    workdir: str
    # The user the harness runs every command as (Harbor's ``[agent].user``); ``None`` keeps the sandbox's default.
    # Both stay off the wire while unset, so a seed for a harness the task declares nothing for reads as before.
    user: str | int | None = Field(default=None, exclude_if=lambda value: value is None)
    # Environment the owner resolved for the harness's commands, over the sandbox's own (Harbor's ``[solution].env``
    # for the oracle, resolved on the owner's host); empty for a harness the task declares nothing for.
    env: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
