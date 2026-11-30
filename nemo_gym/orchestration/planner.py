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
"""Where the components of a job run, and whether the compute is enough for them.

The planner is a pure function of the config. A service states what it needs (`resource_request()`); the compute
states what it has; this module decides which nodes each component runs on, or fails explaining why it cannot.
Executors render a plan and never size anything from a service type.
"""

import warnings

from nemo_gym.orchestration.api import NodePool, SlurmComputeConfig, SubmitConfig
from nemo_gym.orchestration.executors.otel import (
    COLLECTOR_HEALTH_PORT,
    COLLECTOR_SERVICE_NAME,
    OTLP_GRPC_PORT,
    OTLP_HTTP_PORT,
    otel_active,
)
from nemo_gym.orchestration.plan import Plan, PlannedComponent
from nemo_gym.orchestration.services import (
    RayServiceConfig,
    VllmPDServiceConfig,
    VllmServiceConfig,
    walk_components,
)


DRIVER_COMPONENT = "driver"


def pool_offsets(compute: SlurmComputeConfig) -> dict[str, tuple[int, int]]:
    """Each pool's (first node index, node count) within the allocation.

    Pools are laid out contiguously in declaration order, which is the order the single `#SBATCH --nodes` total is
    built from, so pool i owns the nodes after every pool before it.
    """
    offsets: dict[str, tuple[int, int]] = {}
    start = 0
    for name, pool in compute.node_pools.items():
        offsets[name] = (start, pool.nodes)
        start += pool.nodes
    return offsets


def driver_node(config: SubmitConfig, compute: SlurmComputeConfig) -> int:
    """The node the driver runs on: the policy's first node, or the allocation's first.

    The driver reaches the policy on localhost. A multi-node policy serves its API from node 0, and a pinned one
    from its pool's first node.
    """
    policy = config.deployed_services.get(config.policy_service or "")
    if policy is not None and policy.node_pool is not None:
        return pool_offsets(compute)[policy.node_pool][0]
    return 0


def check_capacity(
    service_name: str,
    service: VllmServiceConfig,
    total_nodes: int,
    node_pools: dict[str, NodePool],
    gpus_per_node_values: list[int],
    is_ray_serve: bool,
) -> None:
    """Fail when a vLLM service's request does not fit its nodes, and warn when it leaves GPUs idle.

    `total_nodes` and `node_pools` are the service's own scope: its pool when pinned, the allocation otherwise.
    """
    if not gpus_per_node_values:
        return

    request = service.resource_request()
    max_gpus_per_node = max(gpus_per_node_values)
    tp, pp, replicas = request.gpus_per_group, request.groups_per_replica, request.replicas
    if tp > max_gpus_per_node:
        raise ValueError(
            f"Service '{service_name}' has tensor_parallel_size={tp}, which exceeds gpus_per_node "
            f"({max_gpus_per_node}) on compute '{service.placement}'. A tensor-parallel group must share one node. "
            "Reduce tensor_parallel_size, or use pipeline_parallel_size to span nodes."
        )

    tp_pp = tp * pp
    total_gpus = sum(pool.nodes * pool.gpus_per_node for pool in node_pools.values() if pool.gpus_per_node)

    if total_nodes > 1 and is_ray_serve:
        # Ray Serve's placement-group scheduler packs the aggregate footprint across the cluster.
        gpus_needed = tp_pp * replicas
        gpus_available = total_gpus
        footprint = f"tensor_parallel_size={tp} x pipeline_parallel_size={pp} x number_of_instances={replicas} (ray_serve gateway)"
        scope = f"the total GPUs across all nodes ({gpus_available})"
    elif total_nodes > 1 and replicas > 1:
        # Multi-node data-parallel: each node runs its own equal share of the replicas with
        # local tensor/pipeline parallelism (see _build_vllm_multi_instance_multi_node_command);
        # the per-node share, not the total footprint, has to fit in that node's GPU count.
        instances_per_node = replicas // total_nodes
        gpus_needed = tp_pp * instances_per_node
        gpus_available = max_gpus_per_node
        footprint = (
            f"{instances_per_node} local replica(s) per node (number_of_instances="
            f"{replicas} / {total_nodes} nodes) x tensor_parallel_size={tp} x pipeline_parallel_size={pp}"
        )
        scope = f"a single node's gpus_per_node ({max_gpus_per_node})"
    elif total_nodes > 1:
        # One instance whose pipeline stages span the allocation; each stage's TP group fits a node.
        gpus_needed = tp_pp
        gpus_available = total_gpus
        footprint = f"tensor_parallel_size={tp} x pipeline_parallel_size={pp}"
        scope = f"the total GPUs across all nodes ({gpus_available})"
    else:
        gpus_needed = tp_pp * replicas
        gpus_available = max_gpus_per_node
        footprint = f"tensor_parallel_size={tp} x pipeline_parallel_size={pp} x number_of_instances={replicas}"
        scope = f"the node pool's gpus_per_node ({max_gpus_per_node})"

    if gpus_needed > gpus_available:
        raise ValueError(
            f"Service '{service_name}' requires {gpus_needed} GPUs ({footprint}), which exceeds {scope} "
            f"on compute '{service.placement}'. Reduce number_of_instances/tensor_parallel_size/"
            "pipeline_parallel_size, or add more nodes/GPUs."
        )
    elif gpus_needed < gpus_available:
        warnings.warn(
            f"Service '{service_name}' requires {gpus_needed} GPUs ({footprint}) but compute "
            f"'{service.placement}' provides {scope}, leaving {gpus_available - gpus_needed} GPU(s) idle. "
            "Increase number_of_instances/tensor_parallel_size or reduce gpus_per_node to use the full "
            "allocation.",
            stacklevel=2,
        )


def _nodes_of(
    path: str, service: object, offsets: dict[str, tuple[int, int]], total_nodes: int, driver: int
) -> list[int]:
    """The allocation nodes a component runs on, as the Slurm script has always placed it."""
    pool = getattr(service, "node_pool", None)
    if isinstance(service, RayServiceConfig):
        workers = [
            node
            for name in service.node_pools
            for node in range(offsets[name][0], offsets[name][0] + offsets[name][1])
            if node != driver
        ]
        return [driver, *workers]
    if pool is not None:
        start, count = offsets[pool]
        return list(range(start, start + count))
    if isinstance(service, VllmServiceConfig) and total_nodes > 1:
        return list(range(total_nodes))
    return [driver]


def _system_ports(config: SubmitConfig, total_nodes: int, driver: int) -> list[tuple[str, int, list[int]]]:
    """The ports the job itself holds: (what holds it, the port, the nodes), when telemetry is on.

    The collector listens for OTLP and answers its health probe on the driver's node; the GPU and node exporters
    it scrapes answer on every node.
    """
    if not otel_active(config):
        return []
    held = [
        ("the telemetry collector (OTLP gRPC)", OTLP_GRPC_PORT, [driver]),
        ("the telemetry collector (OTLP HTTP)", OTLP_HTTP_PORT, [driver]),
        ("the telemetry collector (health)", COLLECTOR_HEALTH_PORT, [driver]),
    ]
    everywhere = list(range(total_nodes))
    if config.otel.gpu_metrics_port is not None:
        held.append(("the GPU metrics exporter (otel.gpu_metrics_port)", config.otel.gpu_metrics_port, everywhere))
    if config.otel.node_metrics_port is not None:
        held.append(("the node metrics exporter (otel.node_metrics_port)", config.otel.node_metrics_port, everywhere))
    return held


def _check_ports(components: list[PlannedComponent], system: list[tuple[str, int, list[int]]]) -> None:
    """Fail when two claims on one node name the same port: ports share one namespace per node, whatever the field
    is called. Ports on different nodes never conflict."""
    claims: dict[tuple[int, int], str] = {}

    def claim(label: str, port: int, nodes: list[int]) -> None:
        for node in nodes:
            first = claims.setdefault((node, port), label)
            if first != label:
                raise ValueError(
                    f"{first} and {label} both use port {port} on node {node}. "
                    "Change one of them: components on one node share one port namespace."
                )

    for name, port, nodes in system:
        claim(name, port, nodes)
    for component in components:
        for field, port in component.ports.items():
            claim(f"'{component.path}' ({field})", port, component.nodes)


def plan_kubernetes(config: SubmitConfig) -> Plan:
    """The minimal plan of a Kubernetes job: there is no allocation to carve up, so nothing is placed.

    The scheduler places each pod and the device plugin picks GPU ids, so `nodes` is empty and `gpus` unset; what
    the executor needs is each component's GPU count and its ports. Not stored in the job record.
    """
    components = [
        PlannedComponent(
            path=path,
            service=name,
            nodes=[],
            gpu_count=part.resource_request().gpu_total,
            ports=part.ports(),
        )
        for name, service in config.services.items()
        if hasattr(service, "components")
        for path, part in walk_components(name, service)
    ]
    return Plan(components=components)


def plan_slurm(config: SubmitConfig, compute: SlurmComputeConfig) -> Plan:
    """The plan of a Slurm job: every deployed component, the driver and, when telemetry is on, the collector."""
    offsets = pool_offsets(compute)
    total_nodes = sum(count for _, count in offsets.values()) or 1
    driver = driver_node(config, compute)
    gpu_values = [pool.gpus_per_node for pool in compute.node_pools.values() if pool.gpus_per_node is not None]
    gpus_per_node = max(gpu_values) if gpu_values else None
    components: list[PlannedComponent] = []
    for name, service in config.services.items():
        if not hasattr(service, "components"):
            continue
        for path, part in walk_components(name, service):
            key = path.removeprefix(f"{name}/") if path != name else None
            if path == name and isinstance(service, VllmPDServiceConfig):
                key = "router"
            nodes = _nodes_of(path, part, offsets, total_nodes, driver)
            ports = part.ports(nodes=len(nodes))
            components.append(
                PlannedComponent(
                    path=path,
                    service=name,
                    component=key,
                    nodes=nodes,
                    gpu_count=part.resource_request().gpu_total,
                    pool=getattr(part, "node_pool", None),
                    gpus_per_node=gpus_per_node,
                    ports=ports,
                )
            )
    components.append(PlannedComponent(path=DRIVER_COMPONENT, service=DRIVER_COMPONENT, nodes=[driver]))
    if otel_active(config):
        components.append(
            PlannedComponent(path=COLLECTOR_SERVICE_NAME, service=COLLECTOR_SERVICE_NAME, nodes=[driver])
        )
    pools = {name: list(range(start, start + count)) for name, (start, count) in offsets.items()}
    _check_ports(components, _system_ports(config, total_nodes, driver))
    return Plan(components=components, pools=pools)
