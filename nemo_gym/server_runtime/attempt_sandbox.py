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
"""The attempt sandbox: the sandbox group an Environment Server starts, lends and stops for one episode attempt.

A configured Environment Server lends a sandbox to the agent on every attempt. At seed the Resources Server
declares the group's contents (``SandboxGroupSpec``) and where verification runs (``VerifierMode``).
``BaseEnvironmentServer`` manages the group's lifecycle.
"""

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nemo_gym.core.episode_types import EpisodeId, TaskId
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.config import SandboxConfig
from nemo_gym.sandbox.providers.base import NetworkRule, SandboxResources, SandboxSidecarSpec


# The /prepare_sandbox route a Resources Server serves when it prepares the task in the attempt's sandbox group.
PREPARE_SANDBOX_PATH = "/prepare_sandbox"


class AttemptSandboxConfig(SandboxConfig):
    """The sandbox settings an Environment Server starts each attempt's sandbox group with.

    ``network`` must name a rule, so no attempt starts with the provider's default egress by accident: ``model_only``,
    with ``model_server`` set to the agent's model server, for an agent that only calls the model; ``model_and_tools``
    with ``tool_servers`` naming every server whose tools the episode grants. A rule allows a server's whole host.
    ``ttl_s`` sets the lifetime on providers that enforce it. Allow for the episode timeout, checkpoint pauses
    and cleanup before expiry.

    Attributes:
        image: The main container's image, unless the Resources Server declares one at seed.
        workdir: The working directory the agent and the verifier run in, unless the Resources Server declares one.
    """

    image: str | None = None
    workdir: str | None = None
    ttl_s: int | float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _explicit_network(self) -> "AttemptSandboxConfig":
        if self.network is None:
            raise ValueError("an attempt sandbox needs a network rule, such as network: model_only")
        return self


class VerifierSandboxConfig(AttemptSandboxConfig):
    """A dedicated grader group for a checked model-only agent. The group always has egress disabled."""

    provider: str = Field(min_length=1)
    network: Literal["no_network"] = "no_network"


# Where /verify runs, as the Resources Server declares it at seed; the words are Harbor's verifier modes.
# "none": in the Resources Server, lent no sandbox. "shared": in the group the agent borrowed, after the agent closes.
# "separate": in a fresh group of its own, started right before /verify with no_network, after any agent group stops.
VerifierMode = Literal["none", "shared", "separate"]


class SandboxGroupSidecar(BaseModel):
    """A sidecar container of the attempt's sandbox group, started from its own image beside the main container.

    It serves an environment tool reached over HTTP, an API or MCP. Starting a group with sidecars needs a provider
    that implements ``SupportsSandboxSidecars`` and applies ``no_network`` and ``hosts_only``.

    Attributes:
        egress_hosts: The only hosts the sidecar reaches, such as the API its tool calls (``hosts_only``); empty, it
            reaches none (``no_network``). The main container's network rule never applies to a sidecar.
        tools_port: The port on which the sidecar serves the Resources Server's HTTP tools, if it does. Only an
            Environment Server that grants them to the agent (``grants_tool_sidecars``) starts such a sidecar.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    image: str = Field(min_length=1)
    env: dict[str, str] = Field(default_factory=dict)
    resources: dict[str, Any] = Field(default_factory=dict)
    egress_hosts: list[str] = Field(default_factory=list)
    tools_port: int | None = Field(default=None, ge=1, le=65535)

    # Older seed declarations collect by default. Stateless tools opt out of the pre-verification transfer.
    collect_tool_state: bool = Field(default=True, exclude_if=lambda value: value is True)

    @field_validator("resources")
    @classmethod
    def _known_resources(cls, resources: dict[str, Any]) -> dict[str, Any]:
        SandboxResources.from_mapping(resources)
        return resources

    @property
    def network(self) -> NetworkRule:
        """The sidecar's own network rule: ``hosts_only`` for its ``egress_hosts``, else ``no_network``."""
        return "hosts_only" if self.egress_hosts else "no_network"

    def spec(self, *, provider_options: Mapping[str, Any] | None = None) -> SandboxSidecarSpec:
        """The provider-neutral sidecar spec this declaration starts, with its own ``provider_options``.

        A ``tools_port`` is the one port of the sidecar the main container may reach; the tool host is started on it
        later, at ``/prepare_sandbox``, so the spec names no entrypoint and the create does not wait for it.
        """
        return SandboxSidecarSpec(
            name=self.name,
            image=self.image,
            env=dict(self.env),
            resources=dict(self.resources),
            provider_options=dict(provider_options or {}),
            ports=(self.tools_port,) if self.tools_port is not None else (),
        )


class SandboxGroupSpec(BaseModel):
    """What an attempt's sandbox group holds, as the Resources Server declares it at seed.

    The Environment Server starts the group from its own ``sandbox_config`` (provider, network rule, ``ttl_s``,
    resources) with these declared fields over it, lends it, and stops it. The Resources Server never starts it.

    Attributes:
        image: The main container's image; unset, the Environment Server's ``sandbox_config.image``.
        workdir: The main container's working directory; unset, ``sandbox_config.workdir``.
        env: Environment variables of the main container, over ``sandbox_config.env``.
        files: Text files delivered into the main container before anyone borrows it, keyed by path.
        sidecars: Containers that serve the task's environment tools.
        prepare: The Resources Server prepares the agent group at seed through ``/prepare_sandbox``
            (see ``SimpleResourcesServer.prepare_sandbox``) before the agent borrows it.
    """

    model_config = ConfigDict(extra="forbid")

    image: str | None = None
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    files: dict[str, str] = Field(default_factory=dict)
    sidecars: list[SandboxGroupSidecar] = Field(default_factory=list)
    prepare: bool = False

    @field_validator("sidecars")
    @classmethod
    def _unique_sidecar_names(cls, sidecars: list[SandboxGroupSidecar]) -> list[SandboxGroupSidecar]:
        names = [sidecar.name for sidecar in sidecars]
        if len(set(names)) != len(names):
            raise ValueError(f"sandbox group sidecar names must be unique: {names}")
        return sidecars


class AttemptSandbox(BaseModel):
    """One attempt's sandbox groups as their Environment Server tracks them.

    An episode that holds one is a restart (see ``BaseEnvironmentServer.seed_attempt_sandbox``), so no checkpoint
    exports it, nor the declared files and environment variables in ``group``.

    Attributes:
        key: The agent's group's key in the server's ``OwnedSandboxes``, unique to the attempt; a separate verifier's
            group is ``verifier_key``.
        verifier_mode: Where ``/verify`` runs, as the Resources Server declared it (``VerifierMode``).
        group: What the Resources Server declared at seed, if anything.
        image: The main container's image: the declared one, or else ``sandbox_config.image``.
        workdir: The main container's working directory: the declared one, or else ``sandbox_config.workdir``.
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    verifier_mode: VerifierMode = "none"
    group: SandboxGroupSpec | None = None
    verifier_group: SandboxGroupSpec | None = None
    image: str
    workdir: str

    @property
    def verifier_key(self) -> str:
        """The key of the group a separate verifier runs in."""
        return verifier_group_key(self.key)


def verifier_group_key(key: str) -> str:
    """The key of a separate verifier's group, beside the agent's group under ``key``."""
    return f"{key}/verifier"


class ResourcesPrepareSandboxRequest(BaseModel):
    """Ask the Resources Server to prepare the task in the attempt's started sandbox group.

    It carries the seed's identity and ``task_data``, so a server without session state knows what to prepare. The
    server borrows the group with ``borrow(sandbox_access)`` and releases it before it replies; it never stops it.
    """

    model_config = ConfigDict(extra="forbid")

    resources_session_id: str
    episode_id: EpisodeId
    task_id: TaskId
    task_data: dict[str, Any]
    sandbox_access: SandboxAccess


class ResourcesPrepareSandboxResponse(BaseModel):
    """Confirm the task is prepared in the attempt's sandbox group."""

    model_config = ConfigDict(extra="forbid")

    resources_session_id: str
