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
"""What a service asks for, and where the planner put it.

The models here depend on nothing else in `nemo_gym.orchestration`, so the job record can store a plan without
importing the planner that computes it.
"""

from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field


# The path of the driver in a plan.
DRIVER_COMPONENT = "driver"


class ResourceRequest(BaseModel):
    """What one component needs from the allocation, from its own settings only (never from the pools)."""

    model_config = ConfigDict(extra="forbid")

    # Data-parallel ranks of one engine.
    replicas: int = Field(default=1, ge=1)
    # Pipeline stages of one replica. Stages may sit on different nodes.
    groups_per_replica: int = Field(default=1, ge=1)
    # The tensor-parallel group: GPUs that must share one node. Zero for a router, a driver, a collector.
    gpus_per_group: int = Field(default=0, ge=0)
    # Replicas that depend on each other: placed whole or not at all.
    coupled: bool = False
    # Optional pin to a node pool.
    pool: str | None = None

    @property
    def gpu_total(self) -> int:
        return self.replicas * self.groups_per_replica * self.gpus_per_group


class PlannedComponent(BaseModel):
    """One component's slice of the plan."""

    model_config = ConfigDict(extra="forbid")

    # "llm/prefill"; the driver and the telemetry collector use their own names.
    path: str
    # The top-level service the component belongs to.
    service: str
    # Its key in the parent's `components()`, or "router" for the front of a composite; None for a plain service.
    component: str | None = None
    # The index of this copy, for a copy of a service that runs as several; None for every other component.
    # Not `copy`: that shadows a method of the pydantic model.
    copy_index: int | None = None
    # Allocation node indexes. Several for a service that spans nodes.
    nodes: list[int]
    # Total GPUs requested, from `resource_request()`.
    gpu_count: int = 0
    # GPU ids on each node; None where nothing restricts them.
    gpus: list[int] | None = None
    # The node pool it is pinned to, when it is.
    pool: str | None = None
    # GPUs per node of the allocation, the capacity a launch description may need; None when no pool declares it.
    gpus_per_node: int | None = None
    # Port field name to value.
    ports: dict[str, int] = {}


class Plan(BaseModel):
    """Where every component of one benchmark job runs. Output only: nothing reads it back to place anything."""

    model_config = ConfigDict(extra="forbid")

    components: list[PlannedComponent]
    # The supply: each node pool's allocation node indexes.
    pools: dict[str, list[int]] = {}
    # Node index to the GPUs no component uses on it, where the pools say how many GPUs a node has.
    idle_gpus: dict[int, int] = {}

    def component(self, path: str) -> PlannedComponent:
        return next(c for c in self.components if c.path == path)


class Process(BaseModel):
    """One command and where it runs: an executor starts it as one step across `nodes`."""

    model_config = ConfigDict(extra="forbid")

    # Allocation node indexes the command runs on.
    nodes: list[int]
    # The node pool these nodes are, when the process is pinned to a whole pool.
    pool: str | None = None
    # Processes started on each node; None: the executor's default for the allocation.
    tasks_per_node: int | None = None
    # Runs first, in the same shell (a Ray worker waits for the head here).
    pre_command: str = ""
    command: str


class HealthTarget(BaseModel):
    """The endpoint that says a launched component is up."""

    model_config = ConfigDict(extra="forbid")

    path: str
    port: int
    timeout_seconds: int
    # Index of the process whose first node answers.
    serving_process: int = 0


class LaunchSpec(BaseModel):
    """How to start one component, independent of the executor. Built by `launch()` from the component's own settings
    and its slice of the plan; a renderer turns it into steps and never looks at the service type."""

    model_config = ConfigDict(extra="forbid")

    # The component's path with `/` as `-`: the step name and the log source.
    name: str
    container: str | None = None
    mounts: list[str] = []
    # Values as the service config holds them (`lit:`, `host:` and `runtime:` resolved the same way as today).
    env: dict[str, str] = {}
    processes: list[Process]
    ports: dict[str, int] = {}
    health: HealthTarget | None = None


@dataclass(frozen=True)
class MetricsEndpoint:
    """Where a component serves Prometheus metrics, which the collector pulls. A service type declares it; the
    default is none, so a front, Ray or a hosted model is not scraped."""

    # The name of one of the service's port fields.
    port_field: str = "port"
    path: str = "/metrics"


@dataclass(frozen=True)
class CollectorRef:
    """Where a service pushes traces: the job-level collector's host and its OTLP HTTP port, each a shell expansion
    the job script resolves, since the port is the job's own."""

    host: str
    port: int | str


@dataclass(frozen=True)
class RequestIdSource:
    """How the collector finds the rollout id in an engine's spans: select the spans, read the attribute that holds
    the request id, and extract the id with the pattern (its first group)."""

    span_name: str
    attribute: str
    pattern: str


@dataclass(frozen=True)
class TraceInjection:
    """What a service needs to send its traces to the collector, merged into its launch."""

    # Appended to the service's own launch arguments.
    extra_args: str
    # Merged into the step's environment; the service's own env wins.
    env: dict[str, str] = field(default_factory=dict)
    request_id: RequestIdSource | None = None
