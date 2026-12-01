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
"""The service types a `gym eval submit` config can declare, and how each one starts.

A service states what it needs (`resource_request()`), which fields are ports (`port_fields`), the components it
declares (`components()`) and, from its own settings and its slice of the plan, how to start (`launch()`).
Declarative services describe an endpoint that already exists and are never launched.
"""

import json
import re
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal
from urllib.parse import urlparse

from pydantic import (
    Discriminator,
    Field,
    PrivateAttr,
    SerializationInfo,
    Tag,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from nemo_gym.orchestration.config_base import (
    HOST_ENV_REFS,
    RUNTIME_ENV_PREFIX,
    SAVED_CONFIG,
    HostEnvRefs,
    StrictModel,
    resolve_env_dict,
)
from nemo_gym.orchestration.executors.script_templates import (
    ENSURE_RAY_INSTALLED,
    bash_var,
    escape_for_single_quoted_block,
    render_vllm_ray_symmetric_run,
    render_write_file_from_base64,
)
from nemo_gym.orchestration.plan import (
    CollectorRef,
    HealthTarget,
    LaunchSpec,
    MetricsEndpoint,
    Plan,
    PlannedComponent,
    Process,
    RequestIdSource,
    ResourceRequest,
    TraceInjection,
)
from nemo_gym.orchestration.service_refs import (
    PLACEHOLDER_KEY,
    ServiceAccessors,
    service_host_env_var,
)


# vLLM refuses `--api-server-count` in headless mode ("no API servers are started in headless mode") and exits
# before loading anything. The flag is legitimate on the head node and reaches a service through its own
# extra_args, so it is stripped from the worker command rather than rejected. `--otlp-traces-endpoint` likewise.
_HEADLESS_INCOMPATIBLE_FLAG = re.compile(r"\s--(?:api-server-count|otlp-traces-endpoint)(?:[= ]\S+)?")
# Flags `ray start` refuses on a worker.
_RAY_HEAD_ONLY_FLAG = re.compile(r"\s--(?:port|redis-shard-ports|include-dashboard)(?:[= ]\S+)?")
_RAY_SERVE_GATEWAY_SOURCE_PATH = Path(__file__).resolve().parent / "ray_serve_gateway.py"


def ray_head_address_var(ray_service: str) -> str:
    """The env var the job script exports with a ray service's head host:port."""
    return f"GYM_RAY_ADDRESS_{bash_var(ray_service)}"


def ray_workers_var(ray_service: str, pool: str) -> str:
    """The env var the job script exports with a ray service's worker hosts in one pool."""
    return f"GYM_RAY_{bash_var(ray_service)}_{bash_var(pool)}_WORKERS"


class HealthCheckConfig(StrictModel):
    path: str = "/health"
    # port defaults to None so VllmServiceConfig can fill it from service.port when omitted.
    port: int | None = None
    timeout_seconds: int = 60
    # On a service with components: `with_components` starts every step together; `after_components` starts the
    # service's own step only once each component's health check passes. Needed when the front cannot start
    # before the parts it routes to are up.
    start: Literal["with_components", "after_components"] = "with_components"


class BaseServiceConfig(HostEnvRefs, StrictModel):
    container: str
    # Resolved to the sole compute resource name at validation time when not set.
    placement: str | None = None
    # Name of a node pool in the placed compute's `node_pools`. Pins this service to
    # that pool's slice of the allocation instead of letting it land wherever srun
    # starts, which is how two services get nodes of their own -- a scorer or judge
    # that cannot share a GPU with the policy, or a prefill/decode split. Pools take
    # contiguous node ranges in declaration order. None means the whole allocation.
    node_pool: str | None = None
    health_check: HealthCheckConfig | None = None
    # Values may be prefixed `lit:` (literal), `host:VAR` (read from the submitting
    # machine's env), or `runtime:VAR` (resolved from the job's own env at run time).
    # Every value must use one of these prefixes. See resolve_env_dict.
    env: dict[str, str] = {}
    # Pyxis-style bind mounts passed as --container-mounts.
    # Each entry is "src", "src:dst", or "src:dst:flags" (e.g. "/data:/data:ro").
    mounts: list[str] = []
    # Raw shell statements run before the service command starts, in the same
    # shell (so export/unset and dynamic values like $(hostname -I) work
    # normally) -- e.g. working around an image or engine-version bug that
    # needs an env var set to a real address or a stale one unset before the
    # service binary runs. Unlike `env` (literal key=value pairs only) or a
    # service-specific extra_args (appended to that service's own command
    # line), this runs as its own statement(s) ahead of the command.
    pre_command: str = ""

    @field_validator("env")
    @classmethod
    def _resolve_env_prefixes(cls, v: dict[str, str], info: ValidationInfo) -> dict[str, str]:
        return resolve_env_dict(v, saved_config=bool(info.context and info.context.get(SAVED_CONFIG)))

    # The config fields that hold a port on the node this service runs on. Only the service knows which of its
    # fields are ports, so a type lists them all: the planner reserves each value and refuses two components that
    # claim one on the same node. Each name must be an integer field (checked when the class is created).
    port_fields: ClassVar[tuple[str, ...]] = ("port",)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        for field in cls.port_fields:
            info = cls.model_fields.get(field)
            if info is None or info.annotation not in (int, int | None):
                raise TypeError(f"{cls.__name__}.port_fields names '{field}', which is not an integer field")

    def ports(self, *, nodes: int = 1, gpus_per_node: int | None = None) -> dict[str, int]:
        """The ports this service holds when it runs on `nodes` nodes of `gpus_per_node` GPUs, by field name.
        A field left unset is not one."""
        return {field: value for field in self.port_fields if (value := getattr(self, field)) is not None}

    def components(self, name: str) -> dict[str, "BaseServiceConfig"]:
        """The services this one declares, by key; none for a leaf service.

        A component is itself a service, with its own settings and addresses. The composite is its own front:
        the part callers talk to.
        """
        return {}

    def resource_request(self) -> ResourceRequest:
        """What this service needs from the allocation, from its own settings only. No GPUs unless it says so."""
        return ResourceRequest(pool=self.node_pool)

    def metrics_endpoint(self) -> MetricsEndpoint | None:
        """Where the collector scrapes this component's Prometheus metrics; none by default."""
        return None

    def trace_injection(self, collector: CollectorRef, identity: str) -> TraceInjection | None:
        """What this component needs to push its traces to `collector`, with `identity` as its display name; none
        for a service that does not trace."""
        return None

    def launch(self, planned: PlannedComponent, plan: Plan, trace: TraceInjection | None = None) -> list[LaunchSpec]:
        """How to start this component, from its own settings and its slice of the plan: one spec per step.

        `plan` is for a front that must read its components' slices, and `trace` is what `trace_injection()` returned
        when the job traces.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot be launched")

    def _health_target(self, port: int | None = None) -> HealthTarget | None:
        """The service's health check as a target. `port` is the port the plan gave the component when the check
        was left at the configured one."""
        if self.health_check is None:
            return None
        configured = self.health_check.port
        return HealthTarget(
            path=self.health_check.path,
            port=port if port is not None and configured == getattr(self, "port", None) else configured,
            timeout_seconds=self.health_check.timeout_seconds,
        )


def walk_components(name: str, service: "BaseServiceConfig") -> list[tuple[str, "BaseServiceConfig"]]:
    """The parts of a service, then the service itself, as (path, config).

    A path joins the service name and the component keys with `/`; a leaf service is its own single entry.
    """
    parts = [
        entry for key, part in service.components(name).items() for entry in walk_components(f"{name}/{key}", part)
    ]
    # A service with copies is the sum of its copies and its front: nothing runs as the service itself.
    return parts if getattr(service, "route", None) is not None else [*parts, (name, service)]


def component_step_name(path: str) -> str:
    """The name a component's srun step, log and health check carry: its path with `-` for `/`."""
    return path.replace("/", "-")


class BaseModelServiceConfig(BaseServiceConfig):
    """Base for services that serve a model and can be wired as the policy model."""

    model: str
    port: int = 8000
    served_model_name: str | None = None

    def accessors(self, name: str, plan: Callable[[], Plan] | None = None) -> ServiceAccessors:
        """The fields `service:` references can read. On the driver's node (and not pinned) the service is reached
        on `localhost`; anywhere else its host is the first node the plan gave it, which only the running job
        knows. With a plan the port is the one the plan assigned."""
        planned = plan().component(name) if plan is not None else None
        on_driver_node = (
            planned is None or not planned.nodes or planned.nodes[0] == plan().component("driver").nodes[0]
        )
        deferred = self.node_pool is not None or not on_driver_node
        host = f"${{oc.env:{service_host_env_var(name)}}}" if deferred else "localhost"
        port = planned.ports.get("port", self.port) if planned is not None else self.port
        return ServiceAccessors(
            url=f"http://{host}:{port}/v1",
            host=host,
            port=str(port),
            model=self.served_model_name or self.model,
            host_paths=(name,) if deferred else (),
        )


class NoFront(StrictModel):
    """No front: the copies are separate endpoints and a client chooses between them."""

    kind: Literal["none"] = "none"


class HAProxyFront(StrictModel):
    """An HAProxy in front of the copies, balancing requests over them. It runs in its own container."""

    kind: Literal["haproxy"]
    container: str
    health_check: HealthCheckConfig | None = None
    balance: Literal["roundrobin", "leastconn"] = "roundrobin"
    # An agentic benchmark holds a request open for a long time; the front must not give up on it.
    timeout_seconds: int = 86400


FrontConfig = Annotated[NoFront | HAProxyFront, Field(discriminator="kind")]


class RouteConfig(StrictModel):
    """Run a service as `copies` independent copies, optionally behind a front.

    A copy is a whole engine of the same service, with its own address. It is not `number_of_instances`, which is
    data-parallel ranks inside one engine that share one API port.
    """

    copies: int = Field(ge=1)
    front: FrontConfig = NoFront()

    @field_validator("front", mode="before")
    @classmethod
    def _front_shorthand(cls, v: Any) -> Any:
        # `front: none` is the kind with its defaults; any other kind needs its own settings (a container).
        return {"kind": v} if isinstance(v, str) else v


class HAProxyFrontService(BaseServiceConfig):
    """The front of a routed service when it is an HAProxy: an ordinary zero-GPU service the planner places on the
    driver's node. Built by the routed service, never written by a user."""

    port: int
    copies: int
    balance: str
    timeout_seconds: int

    def launch(self, planned: PlannedComponent, plan: Plan, trace: TraceInjection | None = None) -> list[LaunchSpec]:
        parent = planned.path.rsplit("/", 1)[0]
        servers = [
            f"server copy{i} ${{gym_nodes[{copy.nodes[0]}]}}:{copy.ports['port']} check"
            for i in range(self.copies)
            for copy in [plan.component(f"{parent}/{i}")]
        ]
        timeout = f"{self.timeout_seconds}s"
        lines = [
            "global",
            "    maxconn 100000",
            "defaults",
            "    mode http",
            "    timeout connect 10s",
            f"    timeout client {timeout}",
            f"    timeout server {timeout}",
            "frontend gym",
            f"    bind *:{planned.ports['port']}",
            "    default_backend copies",
            "backend copies",
            f"    balance {self.balance}",
            "    option httpchk GET /health",
            *(f"    {server}" for server in servers),
        ]
        # The batch shell expands the node hostnames inside the double quotes; `printf` writes the config.
        script = (
            "printf '%s\\n' "
            + " ".join(f"'{line}'" for line in lines)
            + " > /tmp/gym-haproxy.cfg && exec haproxy -f /tmp/gym-haproxy.cfg"
        )
        return [
            LaunchSpec(
                name=component_step_name(planned.path),
                container=self.container,
                mounts=self.mounts,
                env=self.env,
                processes=[
                    Process(
                        nodes=planned.nodes,
                        pre_command=self.pre_command,
                        command=f'bash -c "{script}"',
                    )
                ],
                ports=planned.ports,
                health=self._health_target(),
            )
        ]


class VllmServiceConfig(BaseModelServiceConfig):
    type: Literal["vllm"]
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    trust_remote_code: bool = False
    number_of_instances: int = 1
    use_ray_serve: bool = False
    # Raw extra flags appended verbatim to `vllm serve` (e.g. "--max-model-len 8192").
    extra_args: str = ""
    # Port the data-parallel ranks of a multi-node service coordinate on.
    data_parallel_rpc_port: int = 13345
    # Run as independent copies, optionally behind a front. The service is then its copies and its front.
    route: RouteConfig | None = None
    # Set on the copies a routed service builds: which one this is.
    _copy_index: int | None = PrivateAttr(default=None)

    port_fields: ClassVar[tuple[str, ...]] = ("port", "data_parallel_rpc_port")
    # The ports that must differ between copies of one service on a node; the planner assigns them.
    per_copy_fields: ClassVar[tuple[str, ...]] = ("port", "data_parallel_rpc_port")

    def ports(self, *, nodes: int = 1, gpus_per_node: int | None = None) -> dict[str, int]:
        # The coordination port is only bound by data-parallel ranks that span nodes; a Ray Serve gateway starts
        # independent engines and never passes it.
        ports = super().ports(nodes=nodes, gpus_per_node=gpus_per_node)
        gpus = [] if gpus_per_node is None else [gpus_per_node]
        if not (nodes > 1 and self.number_of_instances > 1) or effective_ray_serve(self, nodes, gpus):
            ports.pop("data_parallel_rpc_port", None)
        return ports

    @field_validator("number_of_instances")
    @classmethod
    def _validate_number_of_instances(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"number_of_instances must be >= 1, got {v}")
        return v

    def components(self, name: str) -> dict[str, BaseServiceConfig]:
        """With `route`, the copies `0..N-1` (this service without `route`) and, unless the front is `none`, `front`."""
        if self.route is None:
            return {}
        parts: dict[str, BaseServiceConfig] = {}
        for index in range(self.route.copies):
            copy = self.model_copy(update={"route": None})
            copy._copy_index = index
            parts[str(index)] = copy
        front = self.route.front
        if isinstance(front, HAProxyFront):
            parts["front"] = HAProxyFrontService(
                container=front.container,
                port=self.port,
                copies=self.route.copies,
                balance=front.balance,
                timeout_seconds=front.timeout_seconds,
                health_check=front.health_check or HealthCheckConfig(port=self.port, path="/health"),
            )
        return parts

    def accessors(self, name: str, plan: Callable[[], Plan] | None = None) -> ServiceAccessors:
        """A routed service's connection fields are its front's. With no front there is no single host or port,
        and `url` lists the copies."""
        if self.route is None:
            return super().accessors(name, plan)
        planned = plan()
        model = self.served_model_name or self.model
        if isinstance(self.route.front, HAProxyFront):
            front = planned.component(f"{name}/front")
            host = f"${{oc.env:{service_host_env_var(front.path)}}}"
            port = front.ports["port"]
            return ServiceAccessors(
                url=f"http://{host}:{port}/v1", host=host, port=str(port), model=model, host_paths=(front.path,)
            )
        copies = [planned.component(f"{name}/{index}") for index in range(self.route.copies)]
        return ServiceAccessors(
            url=[f"http://${{oc.env:{service_host_env_var(copy.path)}}}:{copy.ports['port']}/v1" for copy in copies],
            host=None,
            port=None,
            model=model,
            host_paths=tuple(copy.path for copy in copies),
        )

    def resource_request(self) -> ResourceRequest:
        return ResourceRequest(
            replicas=self.number_of_instances,
            groups_per_replica=self.pipeline_parallel_size,
            gpus_per_group=self.tensor_parallel_size,
            pool=self.node_pool,
        )

    def _kv_transfer_flag(self) -> str:
        """The `--kv-transfer-config` of a prefill/decode tier; none for a plain service."""
        return ""

    def _nixl_pre_command(self, port: int) -> str:
        """Shell statements a prefill/decode tier needs before `vllm serve`; none for a plain service."""
        return ""

    def metrics_endpoint(self) -> MetricsEndpoint | None:
        # vLLM serves `/metrics` on its API port without a flag.
        return MetricsEndpoint()

    def trace_injection(self, collector: CollectorRef, identity: str) -> TraceInjection | None:
        return TraceInjection(
            extra_args=f"--otlp-traces-endpoint http://{collector.host}:{collector.port}/v1/traces",
            # vLLM picks the exporter by this variable and defaults to gRPC, so it has to match the HTTP endpoint. It
            # sets no `service.name` of its own: the collector copies this one into `service.name.override`.
            env={"OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf", "OTEL_SERVICE_NAME": identity},
            # vLLM records Gym's `X-Request-Id: <rollout id>-<8 hex>` as `gen_ai.request.id` (prefixed `chatcmpl-`) on
            # its `llm_request` span, the only place the engine span names its rollout.
            request_id=RequestIdSource(
                span_name="llm_request",
                attribute="gen_ai.request.id",
                pattern="^(?:chatcmpl-)?(.+)-[0-9a-f]{8}$",
            ),
        )

    def launch(self, planned: PlannedComponent, plan: Plan, trace: TraceInjection | None = None) -> list[LaunchSpec]:
        """One process on the nodes the plan gave it.

        The command depends on the shape of the deployment: a gateway that creates the instances and routes to
        them when there are more instances than vLLM can place itself, one `vllm serve` per node for data-parallel
        ranks that span nodes, the Ray executor for one instance that spans nodes, and a plain `vllm serve` on one
        node.
        """
        command_nodes = len(planned.nodes)
        # A copy's ports are the ones the plan assigned, which differ from the configured ones when copies share a node.
        port = planned.ports.get("port", self.port)
        rpc_port = planned.ports.get("data_parallel_rpc_port", self.data_parallel_rpc_port)
        gpus_per_node_values = [] if planned.gpus_per_node is None else [planned.gpus_per_node]
        # A pinned service's data-parallel ranks coordinate on its own pool's head. Pointing them at the
        # allocation's head node instead would make two tiers of a prefill/decode pair coordinate through one rank 0.
        # A service that is not pinned but starts on a later node coordinates there too; the default is node 0.
        # The array of node names exists only in the batch shell, so the nested shell reads the component's exported host.
        head = (
            f'"${{{service_host_env_var(planned.path)}}}"'
            if planned.pool is not None or planned.nodes[0] != 0
            else '"$HEAD_NODE_IP"'
        )
        extra_args = f"{self.extra_args} {trace.extra_args}".strip() if trace is not None else self.extra_args
        env = {**(trace.env if trace is not None else {}), **self.env}
        if (
            planned.gpus is not None
            and planned.gpus_per_node is not None
            and len(planned.gpus) < planned.gpus_per_node
        ):
            # The service shares its node: it sees only the GPUs the plan gave it.
            env.setdefault("CUDA_VISIBLE_DEVICES", ",".join(str(gpu) for gpu in planned.gpus))
        kv_transfer = self._kv_transfer_flag()
        trust_remote_code = " --trust-remote-code" if self.trust_remote_code else ""
        resource_flags = (
            "--num-cpus=${SLURM_CPUS_PER_TASK:-$SLURM_CPUS_ON_NODE} "
            "--num-gpus=${SLURM_GPUS_PER_TASK:-$SLURM_GPUS_ON_NODE}"
        )

        serve = (
            f"vllm serve {shlex.quote(self.model)} --port {port} --tensor-parallel-size {self.tensor_parallel_size}"
        )
        if self.served_model_name:
            serve += f" --served-model-name {shlex.quote(self.served_model_name)}"
        if self.pipeline_parallel_size > 1:
            serve += f" --pipeline-parallel-size {self.pipeline_parallel_size}"
        if extra_args:
            serve += " " + extra_args

        if effective_ray_serve(self, command_nodes, gpus_per_node_values):
            # The gateway creates the instances and routes requests via ray.serve. Its source is embedded, so the
            # vLLM container needs no Gym install.
            gateway_args = (
                f"--model {shlex.quote(self.model)} --port {port}"
                f" --tensor-parallel-size {self.tensor_parallel_size}"
                f" --pipeline-parallel-size {self.pipeline_parallel_size}"
                f" --number-of-instances {self.number_of_instances}"
            )
            if gpus_per_node_values:
                gateway_args += f" --gpus-per-node {max(gpus_per_node_values)}"
            if self.trust_remote_code:
                gateway_args += " --trust-remote-code"
            if self.served_model_name:
                gateway_args += f" --served-model-name {shlex.quote(self.served_model_name)}"
            if extra_args:
                gateway_args += f" --extra-args {shlex.quote(extra_args)}"
            write_gateway = render_write_file_from_base64(
                _RAY_SERVE_GATEWAY_SOURCE_PATH.read_text(), "ray_serve_gateway.py"
            )
            fetch_and_run = (
                f"{write_gateway} && pip install --quiet aiohttp && ({ENSURE_RAY_INSTALLED})"
                f" && python3 ray_serve_gateway.py {gateway_args}"
            )
            # Escaped for a double-quoted bash string, so the whole &&-chain stays one opaque token for
            # `ray symmetric-run`'s entrypoint, immune to the outer `bash -lc` parsing its own && operators.
            quoted = fetch_and_run.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
            if command_nodes <= 1:
                # No multi-node Ray cluster to join: the gateway starts its own local Ray instance.
                command = f'bash -lc "{quoted}"'
            else:
                command = render_vllm_ray_symmetric_run(
                    f'bash -c "{quoted}"', command_nodes, resource_flags, service_host_env_var(planned.path)
                )
        elif command_nodes > 1 and self.number_of_instances > 1:
            # Data-parallel replicas span nodes. vLLM's Ray-based DP placement does not spread ranks across nodes, so
            # real multi-node DP runs one `vllm serve` per node: the head node's serves the API and coordinates,
            # the others run `--headless` with a start-rank offset. It does not use Ray; each node's tensor-parallel
            # ranks stay local. number_of_instances divides evenly by the nodes here: the planner checks it.
            dp_size_local = self.number_of_instances // command_nodes
            common = serve + kv_transfer
            dp_flags = (
                f" --data-parallel-size {self.number_of_instances}"
                f" --data-parallel-size-local {dp_size_local}"
                f" --data-parallel-address {head}"
                f" --data-parallel-rpc-port {rpc_port}"
            )
            head_command = common + dp_flags + trust_remote_code
            # vLLM refuses `--api-server-count` in headless mode, and request spans come from the head's API
            # server, so a worker's command drops both.
            worker_command = (
                _HEADLESS_INCOMPATIBLE_FLAG.sub("", common)
                + dp_flags
                + trust_remote_code
                + " --headless"
                + f" --data-parallel-start-rank $(( SLURM_NODEID * {dp_size_local} ))"
            )
            # Both branches go inside a single-quoted `bash -lc '...'`, and the command carries single-quoted JSON
            # flags, so they are escaped or the block ends early and the invocation word-splits.
            command = (
                "bash -lc '\n"
                '    if [ "$SLURM_NODEID" = "0" ]; then\n'
                f"        {escape_for_single_quoted_block(head_command)}\n"
                "    else\n"
                f"        {escape_for_single_quoted_block(worker_command)}\n"
                "    fi\n"
                "'"
            )
        else:
            plain = serve
            if self.number_of_instances > 1:
                plain += f" --data-parallel-size {self.number_of_instances}"
            plain += trust_remote_code + kv_transfer
            if command_nodes > 1:
                # One instance whose parallel footprint spans nodes, on vLLM's own Ray core executor (not Ray
                # Serve). The `ray` CLI is installed on the fly when the image lacks it.
                command = render_vllm_ray_symmetric_run(
                    plain + " --distributed-executor-backend ray",
                    command_nodes,
                    resource_flags,
                    service_host_env_var(planned.path),
                )
            else:
                command = plain

        nixl = self._nixl_pre_command(planned.ports.get("nixl_side_channel_port", 0))
        pre_command = (f"{nixl}\n{self.pre_command}" if self.pre_command else nixl) if nixl else self.pre_command
        return [
            LaunchSpec(
                name=component_step_name(planned.path),
                container=self.container,
                mounts=self.mounts,
                env=env,
                processes=[
                    Process(
                        nodes=planned.nodes,
                        pool=planned.pool if plan.pools.get(planned.pool) == planned.nodes else None,
                        pre_command=pre_command,
                        command=command,
                    )
                ],
                ports=planned.ports,
                health=self._health_target(port),
            )
        ]

    @model_validator(mode="after")
    def _default_health_check(self) -> "VllmServiceConfig":
        # vLLM always exposes /health on its serving port; set it automatically
        # so the sbatch script gets a health check without the user having to repeat the port.
        if self.health_check is None:
            self.health_check = HealthCheckConfig(port=self.port)
        elif self.health_check.port is None:
            self.health_check.port = self.port
        return self


def effective_ray_serve(service: "VllmServiceConfig", total_nodes: int, gpus_per_node_values: list[int]) -> bool:
    """Whether the Ray Serve gateway manages this service's instances/routing instead of vLLM's own DP."""
    if service.use_ray_serve:
        return True
    if not gpus_per_node_values:
        return False
    max_gpus_per_node = max(gpus_per_node_values)
    tp_pp = service.tensor_parallel_size * service.pipeline_parallel_size
    return total_nodes > 1 and service.number_of_instances > 1 and tp_pp > max_gpus_per_node


class VllmPDTierConfig(VllmServiceConfig):
    """One tier of a `vllm_pd` service as deployed. Built by the service, never written by a user."""

    nixl_side_channel_port: int
    kv_transfer_config: dict[str, str]

    port_fields: ClassVar[tuple[str, ...]] = (*VllmServiceConfig.port_fields, "nixl_side_channel_port")
    per_copy_fields: ClassVar[tuple[str, ...]] = (*VllmServiceConfig.per_copy_fields, "nixl_side_channel_port")

    def _kv_transfer_flag(self) -> str:
        # Single-quoted because it is JSON: it travels through the same single-quoted `bash -c` block as the rest
        # of the command, and the escaping there handles it.
        if not self.kv_transfer_config:
            return ""
        return f" --kv-transfer-config {shlex.quote(json.dumps(self.kv_transfer_config, separators=(',', ':')))}"

    def _nixl_pre_command(self, port: int) -> str:
        # The side-channel host is the node's own hostname, known only on the node, so it is a shell statement and
        # not an `env` entry.
        return f"export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)\nexport VLLM_NIXL_SIDE_CHANNEL_PORT={port}"


# Set on the vllm_pd service, never on a tier: the service derives each tier's value.
_PD_SERVICE_ONLY_FIELDS = ("nixl_side_channel_port",)
_DECODE_NIXL_PORT_OFFSET = 1


class VllmPDServiceConfig(BaseModelServiceConfig):
    """Prefill/decode disaggregated vLLM: two tiers behind a vllm-router.

    Its components are the `prefill` and `decode` tiers; the router is the service itself, its front, and
    the one that serves the model. They run as steps named `<name>-prefill`, `<name>-decode` and `<name>`.
    """

    type: Literal["vllm_pd"]
    prefill: VllmServiceConfig
    decode: VllmServiceConfig
    # Prefill's NIXL side-channel port; decode uses this plus 1.
    nixl_side_channel_port: int = 5600
    prefill_policy: str = "cache_aware"
    decode_policy: str = "cache_aware"
    intra_node_data_parallel_size: int = 1
    # An agentic benchmark holds a request open for a long time; the router must not give up on it.
    request_timeout_secs: int = 86400
    log_level: str = "error"
    kv_connector: str = "NixlConnector"
    # "fail" surfaces a broken KV transfer instead of silently recomputing the prefill.
    kv_load_failure_policy: str = "fail"
    _tiers: dict[str, VllmPDTierConfig] = PrivateAttr(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _fill_tier_defaults(cls, data: Any) -> Any:
        # A tier inherits the model identity and container, and takes the next ports after
        # the router's and prefill's, unless it sets its own.
        if not isinstance(data, dict) or not all(isinstance(data.get(t), dict) for t in ("prefill", "decode")):
            return data
        for tier in ("prefill", "decode"):
            misplaced = [f for f in _PD_SERVICE_ONLY_FIELDS if f in data[tier]]
            if misplaced:
                raise ValueError(
                    f"{', '.join(misplaced)} is set on the {tier} tier. Set it on the vllm_pd service itself; "
                    "it applies to both tiers."
                )
        inherited = {"type": "vllm", **{k: data[k] for k in ("container", "model", "served_model_name") if k in data}}
        port = data.get("port", cls.model_fields["port"].default)
        prefill = {**inherited, "port": port + 1, **data["prefill"]}
        decode = {**inherited, "port": port + 2, **data["decode"]}
        rpc_port = prefill.get(
            "data_parallel_rpc_port", VllmServiceConfig.model_fields["data_parallel_rpc_port"].default
        )
        decode.setdefault("data_parallel_rpc_port", rpc_port + 1)
        return {**data, "prefill": prefill, "decode": decode}

    @model_validator(mode="after")
    def _build_tiers(self) -> "VllmPDServiceConfig":
        # Built once and kept private: the deploy-only values stay out of the saved config.
        for name, tier, role, nixl_port in (
            ("prefill", self.prefill, "kv_producer", self.nixl_side_channel_port),
            ("decode", self.decode, "kv_consumer", self.nixl_side_channel_port + _DECODE_NIXL_PORT_OFFSET),
        ):
            # model_construct: the tier is already validated, and env prefixes must not resolve twice.
            self._tiers[name] = VllmPDTierConfig.model_construct(
                _fields_set=tier.model_fields_set,
                **dict(tier),
                nixl_side_channel_port=nixl_port,
                kv_transfer_config={
                    "kv_connector": self.kv_connector,
                    "kv_role": role,
                    "kv_load_failure_policy": self.kv_load_failure_policy,
                },
            )
        if self.health_check is None:
            self.health_check = HealthCheckConfig(port=self.port)
        elif self.health_check.port is None:
            self.health_check.port = self.port
        return self

    def components(self, name: str) -> dict[str, VllmPDTierConfig]:
        return dict(self._tiers)

    def metrics_endpoint(self) -> MetricsEndpoint | None:
        # Scraped as before; whether `vllm-router` serves `/metrics` is unverified.
        return MetricsEndpoint()

    def launch(self, planned: PlannedComponent, plan: Plan, trace: TraceInjection | None = None) -> list[LaunchSpec]:
        """The vllm-router in front of the two tiers.

        A tier is addressed through its front when it has one, through each of its copies when it has copies and no
        front, and otherwise at its head, the first of its nodes (the rest of the tier's ranks are headless).
        """
        endpoints = ""
        for flag, key, tier in (("--prefill", "prefill", self.prefill), ("--decode", "decode", self.decode)):
            tier_path = f"{planned.path}/{key}"
            if tier.route is None:
                addresses = [plan.component(tier_path)]
            elif isinstance(tier.route.front, HAProxyFront):
                addresses = [plan.component(f"{tier_path}/front")]
            else:
                addresses = [plan.component(f"{tier_path}/{index}") for index in range(tier.route.copies)]
            for address in addresses:
                endpoints += f' {flag} "http://${{gym_nodes[{address.nodes[0]}]}}:{address.ports["port"]}"'
        command = (
            "vllm-router"
            f" --prefill-policy {shlex.quote(self.prefill_policy)}"
            f" --decode-policy {shlex.quote(self.decode_policy)}"
            " --vllm-pd-disaggregation"
            f"{endpoints}"
            # All interfaces: the driver and the health probe reach it over localhost.
            " --host 0.0.0.0"
            f" --port {self.port}"
            f" --intra-node-data-parallel-size {self.intra_node_data_parallel_size}"
            f" --request-timeout-secs {self.request_timeout_secs}"
            f" --log-level {shlex.quote(self.log_level)}"
        )
        return [
            LaunchSpec(
                name=component_step_name(planned.path),
                container=self.container,
                mounts=self.mounts,
                env=self.env,
                processes=[
                    Process(
                        nodes=planned.nodes,
                        pool=planned.pool if plan.pools.get(planned.pool) == planned.nodes else None,
                        pre_command=self.pre_command,
                        command=command,
                    )
                ],
                ports=planned.ports,
                health=self._health_target(),
            )
        ]


class RayServiceConfig(BaseServiceConfig):
    type: Literal["ray"]
    # Node pools the cluster spans. The head starts on the driver's node and every
    # other node of these pools joins it as a worker. Empty: a single-node cluster.
    node_pools: list[str] = []
    port: int = 6379
    # Custom Ray resources advertised by each spanned pool's nodes, keyed by pool,
    # e.g. {"aux": {"extra_gpu": 4}}. A benchmark asks for these by name when it
    # manages device placement itself.
    resources: dict[str, dict[str, float]] = {}
    num_cpus: int | None = None
    num_gpus: int | None = None
    # Raw extra flags appended verbatim to `ray start` on every node (e.g. fixed ports).
    extra_args: str = ""

    def launch(self, planned: PlannedComponent, plan: Plan, trace: TraceInjection | None = None) -> list[LaunchSpec]:
        """The head beside the driver, then one step per spanned pool's other nodes, which join the head."""
        name = component_step_name(planned.path)
        head = planned.nodes[0]
        head_pool = next((pool for pool, nodes in plan.pools.items() if head in nodes), None)
        address_var = ray_head_address_var(name)
        # A worker only joins a running head, and the head may still be installing.
        wait_for_head = f'until ray status --address "${address_var}" >/dev/null 2>&1; do sleep 5; done'
        steps = [(name, [head], head_pool if head_pool in self.node_pools else None, False)]
        steps += [
            (f"{name}_{pool}_workers", [node for node in plan.pools[pool] if node != head], pool, True)
            for pool in self.node_pools
            if any(node != head for node in plan.pools[pool])
        ]
        specs = []
        for step_name, nodes, pool, worker in steps:
            # --block keeps the srun step alive: `ray start` daemonises and returns, so without it the step exits
            # the moment the node is up and Slurm tears the service down again.
            command = "ray start --block"
            if worker:
                command += f' --address "${address_var}"'
            else:
                # The head binds the address the workers and the driver dial.
                command += f' --head --port {self.port} --node-ip-address "${{{address_var}%:*}}"'
            if self.num_cpus is not None:
                command += f" --num-cpus {self.num_cpus}"
            if self.num_gpus is not None:
                command += f" --num-gpus {self.num_gpus}"
            resources = self.resources.get(pool, {}) if pool is not None else {}
            if resources:
                # Ray takes fractional custom resources, so the field is float-typed, but a whole number is
                # written as one: {"extra_gpu": 4}, not 4.0.
                resources = {k: int(v) if v.is_integer() else v for k, v in resources.items()}
                command += " --resources=" + shlex.quote(json.dumps(resources, sort_keys=True))
            # Flags `ray start` refuses on a worker reach it through the shared extra_args; Gym decides which
            # nodes are workers, so Gym drops them there.
            extra_args = _RAY_HEAD_ONLY_FLAG.sub("", " " + self.extra_args).strip() if worker else self.extra_args
            if extra_args:
                command += " " + extra_args
            pre_command = f"{self.pre_command.rstrip()}\n{wait_for_head}".lstrip() if worker else self.pre_command
            specs.append(
                LaunchSpec(
                    name=step_name,
                    container=self.container,
                    mounts=self.mounts,
                    env=self.env,
                    processes=[
                        Process(
                            nodes=nodes,
                            tasks_per_node=1 if worker else None,
                            pre_command=pre_command,
                            command=command,
                        )
                    ],
                    ports=planned.ports if not worker else {},
                    health=self._health_target() if not worker else None,
                )
            )
        return specs

    @model_validator(mode="after")
    def _validate_shape(self) -> "RayServiceConfig":
        if self.node_pool is not None:
            raise ValueError(
                f"A ray service spans `node_pools`, not a single `node_pool`; use node_pools: [{self.node_pool}]."
            )
        if len(set(self.node_pools)) != len(self.node_pools):
            raise ValueError(f"A ray service's node_pools lists a pool more than once: {self.node_pools}.")
        unspanned = sorted(set(self.resources) - set(self.node_pools))
        if unspanned:
            raise ValueError(
                f"A ray service sets resources for {', '.join(unspanned)}, which it does not span "
                f"(node_pools: {self.node_pools}). Add the pool to node_pools or drop its resources."
            )
        return self


_HYDRA_UNSAFE_CHARS = frozenset("$,[]{}#?='\"\\")


class DeclarativeServiceConfig(StrictModel):
    """An OpenAI-compatible endpoint that already exists (a hosted judge, say): nothing is deployed
    for it, so it has no container, placement or node pool. It is only addressed through `service:` references."""

    type: Literal["openai_compatible"]
    base_url: str
    model: str
    # `lit:`, `host:` or `runtime:`, like an `env` value. `host:` is read on the submitting machine and written
    # into the job script; `runtime:` is read from the driver's own environment when the job runs. Without one,
    # references to `api_key` get a placeholder, which is what vLLM-style endpoints accept.
    api_key: str | None = None

    _host_api_key_ref: str | None = PrivateAttr(default=None)

    @model_validator(mode="wrap")
    @classmethod
    def _keep_host_api_key_ref(cls, data: Any, handler: Any) -> Any:
        model = handler(data)
        raw = data.get("api_key") if isinstance(data, dict) else None
        if isinstance(raw, str) and raw.startswith("host:"):
            model._host_api_key_ref = raw
        return model

    @field_validator("api_key")
    @classmethod
    def _resolve_api_key(cls, v: str | None, info: ValidationInfo) -> str | None:
        if v is None:
            return None
        try:
            return resolve_env_dict(
                {"api_key": v}, saved_config=bool(info.context and info.context.get(SAVED_CONFIG))
            )["api_key"]
        except ValueError as e:
            raise ValueError(str(e).replace("env['api_key']", "api_key")) from None

    @field_serializer("api_key")
    def _serialize_api_key(self, api_key: str | None, info: SerializationInfo) -> str | None:
        if api_key is None or not (info.context and info.context.get(HOST_ENV_REFS)):
            return api_key
        if self._host_api_key_ref:
            return self._host_api_key_ref
        return api_key if api_key.startswith(RUNTIME_ENV_PREFIX) else f"lit:{api_key}"

    @property
    def runtime_api_key_var(self) -> str | None:
        """The driver env var a `runtime:` key is read from when the job runs."""
        if self.api_key is not None and self.api_key.startswith(RUNTIME_ENV_PREFIX):
            return self.api_key[len(RUNTIME_ENV_PREFIX) :]
        return None

    @field_validator("base_url", "model")
    @classmethod
    def _validate_hydra_safe(cls, v: str) -> str:
        # Both are written into a Hydra override for `gym eval run`, which rejects or interprets these.
        bad = sorted(set(v) & _HYDRA_UNSAFE_CHARS)
        if bad or any(c.isspace() for c in v):
            raise ValueError(
                f"{v!r} contains characters that cannot go into a Hydra override: {''.join(bad) or 'whitespace'}"
            )
        return v

    def accessors(self, name: str, plan: Callable[[], Plan] | None = None) -> ServiceAccessors:
        parsed = urlparse(self.base_url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if (var := self.runtime_api_key_var) is not None:
            api_key = f"${{oc.env:{var}}}"
        else:
            api_key = self.api_key or PLACEHOLDER_KEY
        return ServiceAccessors(
            url=self.base_url, host=parsed.hostname or "", port=str(port), model=self.model, api_key=api_key
        )

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, v: str) -> str:
        parsed = urlparse(v)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"base_url must be an http(s) URL with a host, like 'https://host/v1', got {v!r}")
        try:
            parsed.port
        except ValueError:
            raise ValueError(f"base_url has an invalid port: {v!r}") from None
        return v


# Discriminated union keyed on `type`; Pydantic rejects unknown type values at parse time.
ServiceConfig = Annotated[
    Annotated[VllmServiceConfig, Tag("vllm")]
    | Annotated[RayServiceConfig, Tag("ray")]
    | Annotated[VllmPDServiceConfig, Tag("vllm_pd")]
    | Annotated[DeclarativeServiceConfig, Tag("openai_compatible")],
    Discriminator("type"),
]
