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
    component_step_name,
    effective_ray_serve,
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
    """The node the driver runs on: see `plan_slurm`."""
    return plan_slurm(config, compute).component(DRIVER_COMPONENT).nodes[0]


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


def _ranges(numbers: list[int]) -> str:
    """`[0, 1, 2, 4]` as `0-2,4`."""
    parts: list[str] = []
    for number in sorted(numbers):
        if parts and parts[-1][1] == number - 1:
            parts[-1][1] = number
        else:
            parts.append([number, number])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def plan_lines(plan: Plan, *, hostnames: bool = False) -> list[str]:
    """The plan as a table: the pools, then each component with its nodes, GPUs and ports, then the idle GPUs.

    Nodes are allocation node indexes, or with `hostnames` the shell expansions of their hostnames, for a job script
    that prints the topology when it starts.
    """

    def nodes_text(nodes: list[int]) -> str:
        return " ".join(f"${{gym_nodes[{node}]}}" for node in nodes) if hostnames else _ranges(nodes)

    lines = [f"pool {name}: nodes {nodes_text(nodes)}" for name, nodes in plan.pools.items()]
    for component in plan.components:
        line = f"{component.path}: nodes {nodes_text(component.nodes)}"
        if component.gpu_count > 0:
            line += f"  gpus {'all' if component.gpus is None else _ranges(component.gpus)}"
        if component.ports:
            line += "  ports " + " ".join(f"{field}={port}" for field, port in component.ports.items())
        lines.append(line)
    if plan.idle_gpus:
        lines.append("idle GPUs: " + ", ".join(f"node {node}: {count}" for node, count in plan.idle_gpus.items()))
    return lines


def warn_idle_gpus(plan: Plan) -> None:
    """Warn once when the plan leaves GPUs of the allocation unused: no component asked for them."""
    if plan.idle_gpus:
        total = sum(plan.idle_gpus.values())
        where = ", ".join(f"node {node}: {count}" for node, count in plan.idle_gpus.items())
        warnings.warn(
            f"The plan leaves {total} GPU(s) of the allocation idle ({where}). Add a service or "
            "number_of_instances to use them, or reduce nodes or gpus_per_node.",
            stacklevel=2,
        )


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


def _assign_copy_ports(
    components: list[PlannedComponent], parts: dict[str, object], system: list[tuple[str, int, list[int]]]
) -> None:
    """Give each copy of a routed service ports that no other component holds on its nodes.

    Everything that is not a copy keeps the ports in its config, and so does the front, whose port is the service's
    configured port, so the copies move around it. A copy keeps its configured value unless it is taken on one of
    its nodes, and then takes the next free value above it, in planner order. Copies on other nodes keep theirs.
    """
    taken: dict[int, set[int]] = {}

    def claim(nodes: list[int], port: int) -> None:
        for node in nodes:
            taken.setdefault(node, set()).add(port)

    for _, port, nodes in system:
        claim(nodes, port)
    copies = [component for component in components if component.copy_index is not None]
    for component in components:
        if component.copy_index is None:
            for port in component.ports.values():
                claim(component.nodes, port)
    for component in copies:
        for field in parts[component.path].per_copy_fields:
            if field not in component.ports:
                continue
            port = component.ports[field]
            while any(port in taken.get(node, ()) for node in component.nodes):
                port += 1
            component.ports[field] = port
            claim(component.nodes, port)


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
    components.append(PlannedComponent(path=DRIVER_COMPONENT, service=DRIVER_COMPONENT, nodes=[]))
    return Plan(components=components)


def _legacy_nodes(service: object, offsets: dict[str, tuple[int, int]], total_nodes: int, driver: int) -> list[int]:
    """The nodes a component takes when the pools do not say how many GPUs a node has: the whole pool it is pinned
    to, every node of the allocation for a vLLM service that is not pinned, otherwise the driver's node."""
    pool = getattr(service, "node_pool", None)
    if pool is not None:
        start, count = offsets[pool]
        return list(range(start, start + count))
    if isinstance(service, VllmServiceConfig) and total_nodes > 1:
        return list(range(total_nodes))
    return [driver]


def _ray_nodes(service: RayServiceConfig, offsets: dict[str, tuple[int, int]], driver: int) -> list[int]:
    """A ray service's head on the driver's node, then every other node of the pools it spans. Ray claims every GPU
    of those nodes: no GPU-requesting service may be placed on them."""
    workers = [
        node
        for name in service.node_pools
        for node in range(offsets[name][0], offsets[name][0] + offsets[name][1])
        if node != driver
    ]
    return [driver, *workers]


def _describe_free(free: dict[int, list[int]]) -> str:
    return ", ".join(f"node {node}: {len(ids)}" for node, ids in free.items())


def _pack(
    entries: list[tuple[str, object]], compute: SlurmComputeConfig, offsets: dict[str, tuple[int, int]]
) -> tuple[dict[str, tuple[list[int], list[int] | None]], dict[int, list[int]]]:
    """Place every GPU-requesting component on nodes and GPU ids, biggest first.

    A component that fits on one node takes the lowest free GPU ids of the first node that has enough, so
    services share a node. One that does not fit takes whole free nodes (equal shares) and claims every GPU of
    them. Returns each component's (nodes, GPU ids; None where it claims every GPU), and the free ids left per node.
    """
    node_pool = {node: pool for pool, (start, count) in offsets.items() for node in range(start, start + count)}
    capacity = {node: compute.node_pools[pool].gpus_per_node for node, pool in node_pool.items()}
    free = {node: list(range(capacity[node])) for node in sorted(capacity)}
    placed: dict[str, tuple[list[int], list[int] | None]] = {}
    wanting = [(path, part) for path, part in entries if part.resource_request().gpu_total > 0]
    for path, part in sorted(wanting, key=lambda entry: -entry[1].resource_request().gpu_total):
        request = part.resource_request()
        candidates = [node for node in free if request.pool is None or node_pool[node] == request.pool]
        total = request.gpu_total
        fitting = [node for node in candidates if len(free[node]) >= total]
        if fitting:
            node = fitting[0]
            ids, free[node] = free[node][:total], free[node][total:]
            placed[path] = ([node], ids)
            continue
        per_node = capacity[candidates[0]]
        # A tensor-parallel group never crosses nodes, so a node holds whole groups only: count group slots per node,
        # not GPUs.
        slots = per_node // request.gpus_per_group
        groups = request.replicas * request.groups_per_replica
        needed_nodes = -(-groups // slots) if slots else groups
        whole = [node for node in candidates if len(free[node]) == capacity[node]]
        if len(whole) < needed_nodes:
            raise ValueError(
                f"Service '{path}' needs {total} GPUs ({request.replicas} replica(s) x {request.groups_per_replica} "
                f"stage(s) x {request.gpus_per_group} GPUs), which is {needed_nodes} whole node(s) of {per_node} GPUs, "
                f"but only {len(whole)} are free. Free GPUs per node: {_describe_free({n: free[n] for n in candidates})}. "
                "Reorder or pin the services, reduce parallelism, or add a node."
            )
        # Data-parallel ranks are shared equally by the nodes, so the node count must divide the replicas, and
        # each node's share must still fit; the smallest such count is taken.
        spread = request.replicas > 1 and not effective_ray_serve(part, needed_nodes, [per_node])
        first_fit = needed_nodes
        while (
            first_fit <= len(whole)
            and spread
            and first_fit > 1
            and (request.replicas % first_fit or (request.replicas // first_fit) * request.groups_per_replica > slots)
        ):
            first_fit += 1
        if first_fit > len(whole):
            raise ValueError(
                f"Service '{path}' has number_of_instances={request.replicas}, which must be evenly divisible by the "
                f"number of nodes it spans for multi-node data-parallel deployment - each node hosts an equal share "
                f"of the data-parallel replicas. No whole-node count from {needed_nodes} to {len(whole)} divides it."
            )
        needed_nodes = first_fit
        taken = whole[:needed_nodes]
        for node in taken:
            free[node] = []
        placed[path] = (taken, None)
    return placed, free


def plan_slurm(config: SubmitConfig, compute: SlurmComputeConfig) -> Plan:
    """The plan of a Slurm job: every deployed component, the driver and, when telemetry is on, the collector.

    When every pool says how many GPUs a node has, GPU services are packed by demand, biggest first, so several
    can share a node, each with GPU ids of its own. Otherwise each takes the nodes it always has.
    """
    offsets = pool_offsets(compute)
    total_nodes = sum(count for _, count in offsets.values()) or 1
    gpu_values = [pool.gpus_per_node for pool in compute.node_pools.values()]
    packable = bool(gpu_values) and all(value is not None for value in gpu_values)
    gpus_per_node = max((v for v in gpu_values if v is not None), default=None)

    entries = [
        (path, part)
        for name, service in config.services.items()
        if hasattr(service, "components")
        for path, part in walk_components(name, service)
    ]
    packed, free = _pack(entries, compute, offsets) if packable else ({}, {})

    by_step = {component_step_name(path): (path, part) for path, part in entries}
    policy_path, policy = by_step.get(config.policy_service or "", (None, None))
    if policy_path in packed:
        driver = packed[policy_path][0][0]
    else:
        pinned = getattr(policy, "node_pool", None)
        driver = offsets[pinned][0] if pinned is not None else 0

    components: list[PlannedComponent] = []
    for path, part in entries:
        name = path.split("/")[0]
        service = config.services[name]
        key = path.removeprefix(f"{name}/") if path != name else None
        if path == name and isinstance(service, VllmPDServiceConfig):
            key = "router"
        copy = getattr(part, "_copy_index", None)
        gpus = None
        if path in packed:
            nodes, gpus = packed[path]
        elif isinstance(part, RayServiceConfig):
            nodes = _ray_nodes(part, offsets, driver)
        else:
            nodes = _legacy_nodes(part, offsets, total_nodes, driver)
        components.append(
            PlannedComponent(
                path=path,
                service=name,
                component=key,
                copy_index=copy,
                nodes=nodes,
                gpu_count=part.resource_request().gpu_total,
                gpus=gpus,
                pool=getattr(part, "node_pool", None),
                gpus_per_node=gpus_per_node,
                ports=part.ports(nodes=len(nodes), gpus_per_node=gpus_per_node),
            )
        )
    components.append(PlannedComponent(path=DRIVER_COMPONENT, service=DRIVER_COMPONENT, nodes=[driver]))
    if otel_active(config):
        components.append(
            PlannedComponent(path=COLLECTOR_SERVICE_NAME, service=COLLECTOR_SERVICE_NAME, nodes=[driver])
        )
    pools = {name: list(range(start, start + count)) for name, (start, count) in offsets.items()}
    _assign_copy_ports(components, dict(entries), _system_ports(config, total_nodes, driver))
    _check_ports(components, _system_ports(config, total_nodes, driver))
    idle = {node: len(ids) for node, ids in free.items() if ids}
    return Plan(components=components, pools=pools, idle_gpus=idle)
