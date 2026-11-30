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

import json
import logging
import os
import re
import shlex
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    PrivateAttr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    Tag,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from nemo_gym.orchestration.deprecations import translate_deprecated
from nemo_gym.orchestration.executors.script_templates import (
    ENSURE_RAY_INSTALLED,
    bash_var,
    escape_for_single_quoted_block,
    render_vllm_ray_symmetric_run,
    render_write_file_from_base64,
)
from nemo_gym.orchestration.plan import (
    HealthTarget,
    LaunchSpec,
    Plan,
    PlannedComponent,
    Process,
    ResourceRequest,
)
from nemo_gym.orchestration.service_refs import (
    PLACEHOLDER_KEY,
    SERVER_TYPE_FIELDS,
    SERVICE_REF_PREFIX,
    ServiceAccessors,
    check_host_var_collisions,
    resolve_service_refs,
    service_host_env_var,
)


# Reject unknown fields on all config models so typos in YAML surface immediately.
class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# The node_exporter metrics the collector's local `metrics.jsonl` keeps by default: CPU time, load, memory, pressure
# stall and network/InfiniBand byte totals, plus `up` to tell a filtered exporter from an unreachable one. The rest of
# node_exporter's output (per-port InfiniBand error counters, systemd unit states, NFS mount statistics, hardware
# sensors and the like) is node health rather than benchmark performance, and was about 90% of the file's bytes.
LOCAL_NODE_METRICS = (
    "up",
    "node_cpu_seconds_total",
    "node_load(1|5|15)",
    "node_memory_(MemTotal|MemAvailable|MemFree|Cached|Buffers|Shmem|SwapTotal|SwapFree)_bytes",
    "node_pressure_.*",
    "node_network_(receive|transmit)_bytes_total",
    "node_infiniband_port_data_(received|transmitted)_bytes_total",
)
# Canonical marker left on a resolved `env` value for `runtime:VAR` entries. Executors
# (e.g. slurm_script.py) detect this prefix and emit an unquoted shell reference instead
# of a literal, so the value is picked up from the job's actual environment at run time.
RUNTIME_ENV_PREFIX = "runtime:"


logger = logging.getLogger(__name__)

# `model_dump` context flag: write each `host:` env value as its `host:VAR` reference, so a
# record meant for other readers never holds the submitter's resolved secrets.
HOST_ENV_REFS = "host_env_refs"
# `model_validate` context flag for reading a config that `persist()` saved. Records written before
# `lit:` was kept on the dump hold literals without a prefix; this reads such a value as `lit:`.
SAVED_CONFIG = "saved_config"


class _HostEnvRefs(BaseModel):
    """Remembers which `env` values came from `host:` so a dump can write the reference back."""

    _host_env_refs: dict[str, str] = PrivateAttr(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _keep_host_env_refs(cls, data: Any, handler: Any) -> Any:
        model = handler(data)
        raw = data.get("env") if isinstance(data, dict) else None
        if isinstance(raw, dict):
            model._host_env_refs = {k: v for k, v in raw.items() if isinstance(v, str) and v.startswith("host:")}
        return model

    @field_serializer("env", check_fields=False)
    def _serialize_env(self, env: dict[str, str], info: SerializationInfo) -> dict[str, str]:
        if info.context and info.context.get(HOST_ENV_REFS):
            # Every value keeps a prefix so the record validates again. A resolved `runtime:` value already
            # carries its own; anything else that did not come from `host:` is a literal.
            return {
                k: self._host_env_refs.get(k) or (v if v.startswith(RUNTIME_ENV_PREFIX) else f"lit:{v}")
                for k, v in env.items()
            }
        return env


def resolve_env_dict(env: dict[str, str], *, saved_config: bool = False) -> dict[str, str]:
    """Resolve `lit:`/`host:`/`runtime:` prefixes on `env` values. Every value must use one
    of these prefixes; a missing or misspelled prefix raises rather than being guessed at.
    `saved_config` reads a value without a prefix as `lit:` (see SAVED_CONFIG).

    - `lit:VALUE` -> literal VALUE.
    - `host:VAR` -> read from os.environ[VAR] on the machine running `gym eval submit`;
      raises if VAR isn't set there.
    - `runtime:VAR` -> left unresolved; canonicalized to `runtime:VAR` for executors to
      pick up and reference from the job's own environment at run time.
    """
    resolved = {}
    for key, raw in env.items():
        if raw.startswith("lit:"):
            resolved[key] = raw[len("lit:") :]
        elif raw.startswith("host:"):
            var = raw[len("host:") :]
            if not _ENV_VAR_NAME_RE.match(var):
                raise ValueError(f"env[{key!r}]: {var!r} is not a valid environment variable name for host:{var}")
            value = os.environ.get(var)
            if value is None:
                raise ValueError(
                    f"env[{key!r}] references host:{var}, but {var!r} is not set in the submitting shell's environment"
                )
            resolved[key] = value
        elif raw.startswith(RUNTIME_ENV_PREFIX):
            var = raw[len(RUNTIME_ENV_PREFIX) :]
            if not _ENV_VAR_NAME_RE.match(var):
                raise ValueError(f"env[{key!r}]: {var!r} is not a valid environment variable name for runtime:{var}")
            resolved[key] = f"{RUNTIME_ENV_PREFIX}{var}"
        elif saved_config:
            resolved[key] = raw
        else:
            raise ValueError(
                f"env[{key!r}]: {raw!r} must start with one of the prefixes 'lit:', 'host:', or 'runtime:'"
            )
    return resolved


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


class HealthCheckConfig(_StrictModel):
    path: str = "/health"
    # port defaults to None so VllmServiceConfig can fill it from service.port when omitted.
    port: int | None = None
    timeout_seconds: int = 60
    # On a service with components: `with_components` starts every step together; `after_components` starts the
    # service's own step only once each component's health check passes. Needed when the front cannot start
    # before the parts it routes to are up.
    start: Literal["with_components", "after_components"] = "with_components"


class BaseServiceConfig(_HostEnvRefs, _StrictModel):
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

    def components(self, name: str) -> dict[str, "BaseServiceConfig"]:
        """The services this one declares, by key; none for a leaf service.

        A component is itself a service, with its own settings and addresses. The composite is its own front:
        the part callers talk to.
        """
        return {}

    def resource_request(self) -> ResourceRequest:
        """What this service needs from the allocation, from its own settings only. No GPUs unless it says so."""
        return ResourceRequest(pool=self.node_pool)

    def launch(self, planned: PlannedComponent, plan: Plan) -> list[LaunchSpec]:
        """How to start this component, from its own settings and its slice of the plan: one spec per step.

        `plan` is for a front that must read its components' slices.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot be launched")

    def _health_target(self, *, every_node: bool = False) -> HealthTarget | None:
        if self.health_check is None:
            return None
        return HealthTarget(
            path=self.health_check.path,
            port=self.health_check.port,
            timeout_seconds=self.health_check.timeout_seconds,
            every_node=every_node,
        )


def walk_components(name: str, service: "BaseServiceConfig") -> list[tuple[str, "BaseServiceConfig"]]:
    """The parts of a service, then the service itself, as (path, config).

    A path joins the service name and the component keys with `/`; a leaf service is its own single entry.
    """
    parts = [
        entry for key, part in service.components(name).items() for entry in walk_components(f"{name}/{key}", part)
    ]
    return [*parts, (name, service)]


def component_step_name(path: str) -> str:
    """The name a component's srun step, log and health check carry: its path with `-` for `/`."""
    return path.replace("/", "-")


class BaseModelServiceConfig(BaseServiceConfig):
    """Base for services that serve a model and can be wired as the policy model."""

    model: str
    port: int = 8000
    served_model_name: str | None = None
    # Set by SubmitConfig when an unpinned service may answer on a node other than the driver's.
    _defer_host: bool = PrivateAttr(default=False)

    def accessors(self, name: str) -> ServiceAccessors:
        """The fields `service:` references can read. Without a node pool the service shares the driver's
        node, unless the job has several pools; a pinned one is on its pool's first node. The running job
        knows those hosts."""
        deferred = self.node_pool is not None or self._defer_host
        host = f"${{oc.env:{service_host_env_var(name)}}}" if deferred else "localhost"
        return ServiceAccessors(
            url=f"http://{host}:{self.port}/v1",
            host=host,
            port=str(self.port),
            model=self.served_model_name or self.model,
            host_deferred=deferred,
        )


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

    @field_validator("number_of_instances")
    @classmethod
    def _validate_number_of_instances(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"number_of_instances must be >= 1, got {v}")
        return v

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

    def _nixl_pre_command(self) -> str:
        """Shell statements a prefill/decode tier needs before `vllm serve`; none for a plain service."""
        return ""

    def launch(self, planned: PlannedComponent, plan: Plan) -> list[LaunchSpec]:
        """One process on the nodes the plan gave it.

        The command depends on the shape of the deployment: a gateway that creates the instances and routes to
        them when there are more instances than vLLM can place itself, one `vllm serve` per node for data-parallel
        ranks that span nodes, the Ray executor for one instance that spans nodes, and a plain `vllm serve` on one
        node.
        """
        per_node = bool(getattr(self, "server_per_node", False))
        # One server per node is a single-node command that runs on every node of the pool.
        command_nodes = 1 if per_node else len(planned.nodes)
        gpus_per_node_values = [] if planned.gpus_per_node is None else [planned.gpus_per_node]
        # A pinned service's data-parallel ranks coordinate on its own pool's head. Pointing them at the
        # allocation's head node instead would make two tiers of a prefill/decode pair coordinate through one rank 0.
        head = f"${{gym_nodes[{planned.nodes[0]}]}}" if planned.pool is not None else '"$HEAD_NODE_IP"'
        kv_transfer = self._kv_transfer_flag()
        trust_remote_code = " --trust-remote-code" if self.trust_remote_code else ""
        resource_flags = (
            "--num-cpus=${SLURM_CPUS_PER_TASK:-$SLURM_CPUS_ON_NODE} "
            "--num-gpus=${SLURM_GPUS_PER_TASK:-$SLURM_GPUS_ON_NODE}"
        )

        serve = f"vllm serve {shlex.quote(self.model)} --port {self.port} --tensor-parallel-size {self.tensor_parallel_size}"
        if self.served_model_name:
            serve += f" --served-model-name {shlex.quote(self.served_model_name)}"
        if self.pipeline_parallel_size > 1:
            serve += f" --pipeline-parallel-size {self.pipeline_parallel_size}"
        if self.extra_args:
            serve += " " + self.extra_args

        if effective_ray_serve(self, command_nodes, gpus_per_node_values):
            # The gateway creates the instances and routes requests via ray.serve. Its source is embedded, so the
            # vLLM container needs no Gym install.
            gateway_args = (
                f"--model {shlex.quote(self.model)} --port {self.port}"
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
            if self.extra_args:
                gateway_args += f" --extra-args {shlex.quote(self.extra_args)}"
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
                command = render_vllm_ray_symmetric_run(f'bash -c "{quoted}"', command_nodes, resource_flags)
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
                f" --data-parallel-rpc-port {self.data_parallel_rpc_port}"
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
                    plain + " --distributed-executor-backend ray", command_nodes, resource_flags
                )
            else:
                command = plain

        nixl = self._nixl_pre_command()
        pre_command = (f"{nixl}\n{self.pre_command}" if self.pre_command else nixl) if nixl else self.pre_command
        return [
            LaunchSpec(
                name=component_step_name(planned.path),
                container=self.container,
                mounts=self.mounts,
                env=self.env,
                processes=[Process(nodes=planned.nodes, pool=planned.pool, pre_command=pre_command, command=command)],
                ports=planned.ports,
                health=self._health_target(every_node=per_node and isinstance(self, VllmNodeServiceConfig)),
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


class VllmNodeServiceConfig(VllmServiceConfig):
    server_per_node: bool = False
    _node_count: int = PrivateAttr(default=1)

    def accessors(self, name: str) -> ServiceAccessors:
        """With one server per node, `url` is the list of every node's URL, and `host` the first node's."""
        accessors = super().accessors(name)
        if not self.server_per_node:
            return accessors
        return replace(accessors, url=self.node_urls(self._node_count))

    def node_host_var(self, index: int) -> str:
        """The env var the batch script exports with the host of one node of this service's pool."""
        return f"GYM_POOL_{bash_var(self.node_pool)}_NODE_{index}"

    def node_urls(self, count: int) -> list[str]:
        """One base URL per node, with each host left for the driver to resolve from its env var."""
        return [f"http://${{oc.env:{self.node_host_var(i)}}}:{self.port}/v1" for i in range(count)]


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
    server_per_node: bool
    kv_transfer_config: dict[str, str]

    def _kv_transfer_flag(self) -> str:
        # Single-quoted because it is JSON: it travels through the same single-quoted `bash -c` block as the rest
        # of the command, and the escaping there handles it.
        if not self.kv_transfer_config:
            return ""
        return f" --kv-transfer-config {shlex.quote(json.dumps(self.kv_transfer_config, separators=(',', ':')))}"

    def _nixl_pre_command(self) -> str:
        # The side-channel host is the node's own hostname, known only on the node, so it is a shell statement and
        # not an `env` entry.
        return (
            "export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)\n"
            f"export VLLM_NIXL_SIDE_CHANNEL_PORT={self.nixl_side_channel_port}"
        )


# Set on the vllm_pd service, never on a tier: the service derives each tier's value.
_PD_SERVICE_ONLY_FIELDS = ("server_per_node", "nixl_side_channel_port")
_DECODE_NIXL_PORT_OFFSET = 1


class VllmPDServiceConfig(BaseModelServiceConfig):
    """Prefill/decode disaggregated vLLM: two tiers behind a vllm-router.

    Its components are the `prefill` and `decode` tiers; the router is the service itself, its front, and
    the one that serves the model. They run as steps named `<name>-prefill`, `<name>-decode` and `<name>`.
    """

    type: Literal["vllm_pd"]
    prefill: VllmServiceConfig
    decode: VllmServiceConfig
    # Run an independent server on every node of each tier's pool instead of one data-parallel
    # engine across them. The router then lists each node as its own endpoint.
    server_per_node: bool = False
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
                server_per_node=self.server_per_node,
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

    def launch(self, planned: PlannedComponent, plan: Plan) -> list[LaunchSpec]:
        """The vllm-router in front of the two tiers, which it addresses at the nodes the plan gave each.

        A tier's API rank runs on its head (the first of its nodes; the rest are headless), except a tier that runs
        one server per node, which the router lists node by node.
        """
        endpoints = ""
        for flag, key, tier in (("--prefill", "prefill", self.prefill), ("--decode", "decode", self.decode)):
            tier_nodes = plan.component(f"{planned.path}/{key}").nodes
            for node in tier_nodes if self.server_per_node else tier_nodes[:1]:
                endpoints += f' {flag} "http://${{gym_nodes[{node}]}}:{tier.port}"'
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
                    Process(nodes=planned.nodes, pool=planned.pool, pre_command=self.pre_command, command=command)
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

    def launch(self, planned: PlannedComponent, plan: Plan) -> list[LaunchSpec]:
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


class DeclarativeServiceConfig(_StrictModel):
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

    def accessors(self, name: str) -> ServiceAccessors:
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
    Annotated[VllmNodeServiceConfig, Tag("vllm")]
    | Annotated[RayServiceConfig, Tag("ray")]
    | Annotated[VllmPDServiceConfig, Tag("vllm_pd")]
    | Annotated[DeclarativeServiceConfig, Tag("openai_compatible")],
    Discriminator("type"),
]


class NodePool(_StrictModel):
    partition: str
    nodes: int = 1
    ntasks_per_node: int = 1
    # Structured field the executor uses for smart deployment decisions (e.g. multi-instance vLLM).
    gpus_per_node: int | None = None
    # Arbitrary #SBATCH directives forwarded verbatim for options we don't model explicitly.
    extra_args: dict[str, str] = {}


class BaseComputeConfig(_StrictModel):
    pass


class SlurmComputeConfig(BaseComputeConfig):
    type: Literal["slurm"]
    account: str
    hostname: str | None = None  # None means we're already on the login node; skip SSH.
    # Submit-side variables explicitly exported before sbatch, without writing values
    # into job.sh or the resolved config. Runtime-only Slurm variables stay untouched.
    forward_env: list[str] = []

    @field_validator("forward_env")
    @classmethod
    def _validate_forward_env(cls, names: list[str]) -> list[str]:
        for name in names:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError(f"Invalid forward_env variable name: {name!r}")
        return names

    walltime: str | None = None
    node_pools: dict[str, NodePool] = {}
    extra_args: dict[str, str] = {}  # Job-level #SBATCH directives (e.g. --comment, --mail-user).
    # Snapshot every node's Lustre metadata request counters at each phase of a benchmark's job into
    # `<benchmark dir>/logs/lustre-md-stats-<slurm job id>.tsv`; `gym eval lustre-stats` reads it.
    lustre_md_stats: bool = False

    @model_serializer(mode="wrap")
    def _omit_unset_lustre_md_stats(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Off, the saved config is the one a launcher without the field writes and can read back.
        data = handler(self)
        if not self.lustre_md_stats:
            data.pop("lustre_md_stats", None)
        return data


class KubernetesComputeConfig(BaseComputeConfig):
    type: Literal["kubernetes"]
    context: str | None = None  # kubeconfig context; None means whatever is already current.
    namespace: str = "default"
    # v1 is single-node only: one implicit pool, sized by this rather than named node_pools.
    gpus_per_node: int | None = None
    node_selector: dict[str, str] = {}
    service_account: str | None = None
    # A pre-existing PVC, mounted at job.output_path in every container. Required: the driver
    # container always mounts this volume, so an unset pvc_name would leave that reference
    # dangling and the pod rejected outright ("volumeMounts[0].name: Not found").
    pvc_name: str
    # Memory *request* per requested GPU on a service container (e.g. "32Gi"). Without it a pod
    # is QoS class BestEffort, which the kubelet kills first under node memory pressure.
    memory_per_gpu: str = "32Gi"
    extra_args: dict[str, str] = {}  # Forwarded verbatim as pod labels/annotations.
    # Seconds after a Job finishes before k8s garbage-collects it and its pods. 24h by default so
    # finished Jobs don't need manual cleanup, but logs/results stay around long enough to check.
    ttl_seconds_after_finished: int = 60 * 60 * 24
    # Kills a still-Running Job (e.g. a hung vLLM) after this long, freeing its GPUs. None (the
    # default) sets no deadline -- benchmark runtimes vary too widely for one default to be safe.
    active_deadline_seconds: int | None = None


ComputeConfig = Annotated[
    Annotated[SlurmComputeConfig, Tag("slurm")] | Annotated[KubernetesComputeConfig, Tag("kubernetes")],
    Discriminator("type"),
]


class ResumeConfig(_StrictModel):
    # Infrastructure retries the chain admits, at most this many: preemption, node failure and boot failure, or a
    # retry the saved evidence names after another stop. A generic FAILED, an out-of-memory kill or a deadline stops
    # the chain instead.
    # Scheduler TIMEOUT continues planned segments within max_walltime; it is not a model timeout.
    max_retries: int = Field(default=3, ge=0)
    # Optional cap on the chain's total accumulated walltime, as a Slurm-style
    # duration string (e.g. "48:00:00"). None means resume until max_retries is
    # spent on infrastructure failures, or the job completes/is cancelled.
    max_walltime: str | None = None
    # Partial overrides of the recovery outcome policy (RecoveryOutcomePolicyConfig): `by_failure_kind`,
    # `by_status_code` and `default_action` choose which saved failures recovery retries, re-judges (verify) or
    # fails. Entries it does not name keep their defaults. It is validated as the Python API validates it, at
    # config load: registered failure kinds, status codes 400-599, and no `count_as_zero`. Recovery and the
    # in-job continuation read it from the run's saved config. Precedence: an explicit Python `outcome_policy`
    # argument to `recover()` / `inspect_recovery()` replaces it, and it replaces the defaults; the budget flags
    # (`--extend-retries`, `--max-walltime`) are separate and unchanged. There is no CLI flag for it.
    recovery_outcome_policy: dict[str, Any] | None = None

    @field_validator("recovery_outcome_policy")
    @classmethod
    def _validate_recovery_outcome_policy(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            # Imported here: recovery imports the executors, which import this module.
            from nemo_gym.eval.recovery.policy import configured_outcome_policy

            configured_outcome_policy(value)
        return value

    @model_serializer(mode="wrap")
    def _omit_unset_recovery_outcome_policy(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # A run without the section saves the same config, and the same resume_config accounting, as before it existed.
        data = handler(self)
        if self.recovery_outcome_policy is None:
            data.pop("recovery_outcome_policy", None)
        return data


_COMMAND_AND_RUN = (
    "sets both `command` and `run`, but `run` only configures `gym eval run`, which `command` replaces. "
    "Fold those settings into the command, or drop it."
)


# `gym eval run` options for a task TARGET that exist only as command-line flags: a `run` key of that name is not
# read, so a submitted target refuses it rather than run every task.
_TARGET_FLAGS = frozenset({"only_tasks", "exclude_tasks", "skip_unloadable"})


_REVERIFY_STEP_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class ReverifyStepConfig(_StrictModel):
    """One `gym eval reverify` the driver runs over a benchmark's rollouts after `gym eval run` succeeds.

    The step re-judges every saved rollout with another resources server (a judge that labels rollouts, for
    instance) and writes `<bench dir>/artifacts/rollouts_<step name>.jsonl`; the run's own rollouts and rewards are
    not changed. It runs before the exports, and its failure does not fail the job.
    """

    # Config files of the resources server and of any judge model server it calls, relative to the Gym checkout.
    config: list[str] = Field(min_length=1)
    # Hydra overrides for `gym eval reverify`, flattened to +key=value tokens.
    overrides: dict[str, Any] = {}


class BenchmarkRunConfig(_StrictModel):
    # Hydra overrides forwarded to `gym eval prepare`. Flattened to +key=value tokens.
    prepare: dict[str, Any] = {}
    # Hydra overrides forwarded to `gym eval run`. The policy model's wiring is injected here at
    # validation time so all executors see it uniformly via flatten_run_args.
    run: dict[str, Any] = {}
    # A Harbor task TARGET (a task folder, a folder of task folders, or a `harbor:<dataset>` reference) with the
    # harness (`agent`) and sandbox provider that run it. `gym eval run` receives them as its TARGET, `--agent` and
    # `--sandbox`, ahead of the `run` overrides, which are `+key=value` tokens and can carry neither a positional
    # argument nor a command-line flag. The run prepares the target itself; `prepare`, when set, still runs exactly
    # as configured before it (for example a dataset adapter that writes the task folders the target names).
    target: str | None = Field(default=None, min_length=1)
    agent: str | None = Field(default=None, min_length=1)
    sandbox: str | None = Field(default=None, min_length=1)
    # Settled by submit and kept in the saved config so a resumed job renders the same script; a config submitted
    # again keeps them. Users write `run.policy_model` instead.
    policy_service: str | None = None
    policy_model_type: str | None = None
    # Shell script the driver runs INSTEAD of `gym eval run`, for a benchmark whose
    # harness is not Gym's own runner -- one that provisions external machines and
    # drives Gym from there, for instance. `prepare` still runs first, and the
    # driver exports NEMO_GYM_BENCH_DIR for both native and command benchmarks, using
    # the bound run directory rather than the host working-directory alias. Command
    # benchmarks additionally receive the policy's base URL, model name and
    # API key (when the job has a policy model) so the script can reach the served
    # model without repeating its address.
    command: str | None = None
    # Post-run exports of this benchmark's rollouts, by exporter name (see `gym eval export`). Each value is that
    # exporter's settings; they override `job.export` setting by setting, and `null` drops an inherited export.
    export: dict[str, dict[str, Any] | None] = {}
    # Reverify steps over this benchmark's rollouts, by step name, run after `gym eval run` succeeds and before
    # the exports (see ReverifyStepConfig).
    reverify: dict[str, ReverifyStepConfig] = {}

    @model_validator(mode="after")
    def _validate_command(self, info: ValidationInfo) -> "BenchmarkRunConfig":
        if unnamed := [name for name in self.reverify if not _REVERIFY_STEP_NAME_RE.fullmatch(name)]:
            raise ValueError(f"Reverify step names must be lowercase snake_case: {', '.join(unnamed)}.")
        if "materialized_inputs" in self.reverify:
            raise ValueError("Reverify step name 'materialized_inputs' would overwrite the run's input file.")
        if self.command is not None and self.reverify:
            raise ValueError(
                "A benchmark sets both `command` and `reverify`, but a reverify step reads the rollouts file "
                "`gym eval run` writes, which `command` replaces. Drop `reverify`, or run through `gym eval run`."
            )
        if self.command is not None and any(settings is not None for settings in self.export.values()):
            raise ValueError(
                "A benchmark sets both `command` and `export`, but an export reads the rollouts file `gym eval run` "
                "writes, which `command` replaces. Drop `export`, or run through `gym eval run`."
            )
        # A saved config holds the policy keys driver.policy_model wrote into a command's run at submit, which
        # the command reads as NEMO_GYM_POLICY_*. SubmitConfig checks a saved command, where the policy is known.
        if self.command is not None and self.run and not (info.context and info.context.get(SAVED_CONFIG)):
            raise ValueError(f"A benchmark {_COMMAND_AND_RUN}")
        if self.target is None and (self.agent is not None or self.sandbox is not None):
            raise ValueError(
                "A benchmark sets `agent` or `sandbox` without a `target`; they apply to a task `target`."
            )
        if self.target is not None and self.agent is None:
            raise ValueError(
                "A benchmark sets a `target` without an `agent`; a task target needs a harness to run it."
            )
        if self.target is not None and (flags := sorted(_TARGET_FLAGS & set(self.run))):
            # `gym eval run` reads these from its command line, not its config: under `run` they would be ignored.
            raise ValueError(
                f"A benchmark with a `target` sets {', '.join(f'`{flag}`' for flag in flags)} under `run`, where "
                "`gym eval run` does not read them: it takes task selection and the unloadable waiver only as "
                "command-line flags, which a submitted target does not pass."
            )
        if self.target is not None and self.command is not None:
            raise ValueError(
                "A benchmark sets both `command` and `target`, but a target runs through `gym eval run`, "
                "which `command` replaces. Drop one."
            )
        if self.command is not None and self.resume_config is not None:
            raise ValueError(
                "A benchmark sets both `command` and `resumable`, but a resumed job only passes "
                "`resume_from_cache` to `gym eval run`, so a `command` would restart from zero. "
                "Drop `resumable`, or run through `gym eval run`."
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_target(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # A benchmark without a task target saves the same config as before the fields existed.
        data = handler(self)
        for key in ("target", "agent", "sandbox"):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    # True enables auto-resume with ResumeConfig defaults; pass a ResumeConfig to tune
    # max_retries/max_walltime. False (default) leaves fire-and-forget submission unchanged.
    # Only executors that declare `supports_resumable = True` may set this (see
    # SubmitConfig validation in submit.py). Not allowed with `command`.
    resumable: bool | ResumeConfig = False

    @property
    def resume_config(self) -> ResumeConfig | None:
        if self.resumable is False:
            return None
        return ResumeConfig() if self.resumable is True else self.resumable


_POOL_VARIABLE = re.compile(r"GYM_POOL_(?P<pool>[A-Z0-9_]+?)_NODES?(?:_\d+)?\b")

_POLICY_NODE = "policy_model"
_POLICY_VARS = ("policy_base_url", "policy_model_name", "policy_api_key")
_IMPLICIT_POLICY_TYPE = "openai_model"
_POLICY_WIRING = (
    "The policy is the server named `policy_model`, wired like any other: in a benchmark's `run`, write "
    "`policy_model: {responses_api_models: {<type>: service:<name>}}`. With a single model service in `services` "
    "it is bound without writing anything."
)


class GymInstallConfig(_StrictModel):
    repo: str = "https://github.com/NVIDIA-NeMo/gym"
    ref: str  # Git tag or commit hash.


class DriverConfig(_HostEnvRefs, _StrictModel):
    container: str = "python:3.12"
    gym_install: GymInstallConfig | None = None
    benchmarks: dict[str, BenchmarkRunConfig] = Field(min_length=1)
    # Values may be prefixed `lit:` (literal), `host:VAR` (read from the submitting
    # machine's env), or `runtime:VAR` (resolved from the job's own env at run time).
    # Every value must use one of these prefixes. See resolve_env_dict.
    env: dict[str, str] = {}
    # Pyxis-style bind mounts passed as --container-mounts.
    # Each entry is "src", "src:dst", or "src:dst:flags" (e.g. "/data:/data:ro").
    mounts: list[str] = []

    @field_validator("env")
    @classmethod
    def _resolve_env_prefixes(cls, v: dict[str, str], info: ValidationInfo) -> dict[str, str]:
        return resolve_env_dict(v, saved_config=bool(info.context and info.context.get(SAVED_CONFIG)))


class JobConfig(_StrictModel):
    # Remote base directory. Each submit creates a timestamped subdirectory here.
    output_path: str
    # Post-run exports every benchmark runs by default, by exporter name; a benchmark's own `export` override
    # them. Benchmarks that run a `command` take none of them.
    export: dict[str, dict[str, Any] | None] = {}


class OtelConfig(_StrictModel):
    """An OpenTelemetry collector beside every benchmark job: scrapes each model service's
    Prometheus `/metrics`, receives OTLP from the job's own processes on ports the job picks, and ships
    both to an OTLP/HTTP backend while keeping a copy under `<job dir>/otel/`. On by default, so
    a run is observable unless it opts out. Remote export needs `endpoint`, `service_name` and
    a token from the submitting shell; without the token, only the local copies are written."""

    enabled: bool = True
    # Keep local JSONL collection when remote export is off. A missing token forces this false.
    remote_export: bool = True
    # Collector binary: a path on the compute nodes (the release tarball's static `otelcol-contrib`
    # on shared storage) when `container` is unset, else a path inside `container`.
    binary: str = "otelcol-contrib"
    # Optional image for the collector step. Unset runs the binary directly on the node, which is
    # what enroot-based clusters need: the upstream collector image is distroless, and enroot
    # cannot start a container without /bin/sh.
    container: str | None = None
    # OTLP/HTTP ingest base URL (`/v1/metrics` etc. are appended by the exporter).
    endpoint: str | None = None
    # Env var holding the ingest bearer token on the machine running `gym eval submit`. Read at
    # submit time and forwarded into the job's environment; never written into the job directory.
    token_env: str = "OTEL_TOKEN"
    # Sent as the `service.name` resource attribute: the identity the backend routes the token by.
    service_name: str | None = None
    # Display identity of the scraped metrics in the backend (`service.name.override`).
    component: str = "gym-vllm"
    # Gym's own nemo-lens telemetry; needs `driver.gym_install`, which installs the `telemetry` extra.
    gym_telemetry: bool = True
    # Gym span groups to switch on: a preset or comma-separated names (`default`, `verify`, `sandbox`, ...).
    gym_span_groups: str = "default,verify"
    # Ship Gym's Python logging as OTel logs too (trace-correlated), through the same collector.
    gym_logs: bool = True
    # One vLLM span per request (queue, prefill, decode, tokens) into the rollout trace; needs the OTel SDK in the image.
    vllm_traces: bool = False
    # Node-level exporters that clusters commonly run as system services on every compute node;
    # scraped on localhost when set, skipped when null. DCGM gives per-GPU activity/memory/power,
    # node_exporter gives CPU/memory/network/disk. A closed port only logs scrape errors.
    gpu_metrics_port: int | None = 9400
    node_metrics_port: int | None = 9100
    # node_exporter metrics kept in the local `metrics.jsonl`, as regular expressions matched against the whole
    # metric name; the remote export keeps all of them. null keeps every node_exporter metric locally too.
    local_node_metrics: list[str] | None = Field(default_factory=lambda: list(LOCAL_NODE_METRICS))
    # More patterns kept on top of `local_node_metrics`, so a run can add a family without restating the list.
    local_node_metrics_extra: list[str] = Field(default_factory=list)
    scrape_interval_seconds: int = 15
    health_check_timeout_seconds: int = 300

    @field_validator("local_node_metrics", "local_node_metrics_extra")
    @classmethod
    def _validate_metric_patterns(cls, v: list[str] | None) -> list[str] | None:
        for pattern in v or ():
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"{pattern!r} is not a valid regular expression: {e}") from e
        return v

    @field_validator("token_env")
    @classmethod
    def _validate_token_env(cls, v: str) -> str:
        if not _ENV_VAR_NAME_RE.match(v):
            raise ValueError(f"otel.token_env: {v!r} is not a valid environment variable name")
        return v

    @field_validator("scrape_interval_seconds", "health_check_timeout_seconds")
    @classmethod
    def _validate_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"must be >= 1, got {v}")
        return v


class SubmitConfig(_StrictModel):
    services: dict[str, ServiceConfig]
    compute: dict[str, ComputeConfig]
    driver: DriverConfig
    job: JobConfig
    otel: OtelConfig = OtelConfig()

    _deferred_host_services: set[str] = PrivateAttr(default_factory=set)
    _implicit_policies: list[str] = PrivateAttr(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _translate_deprecated_fields(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, dict):
            return data
        saved_config = bool(info.context and info.context.get(SAVED_CONFIG))
        data, notices = translate_deprecated(data, saved_config=saved_config)
        for notice in notices:
            if saved_config:
                logger.info(notice)
            else:
                warnings.warn(notice, stacklevel=2)
        return data

    @property
    def deployed_services(self) -> dict[str, ServiceConfig]:
        """`services` that run in the job, each expanded into its components, by step name."""
        deployed: dict[str, ServiceConfig] = {}
        for name, service in self.services.items():
            if isinstance(service, DeclarativeServiceConfig):
                continue
            deployed.update({component_step_name(path): part for path, part in walk_components(name, service)})
        return deployed

    @model_validator(mode="after")
    def _resolve_and_validate_placements(self, info: ValidationInfo) -> "SubmitConfig":
        compute_names = set(self.compute)

        if len(compute_names) > 1:
            raise ValueError(f"Multiple compute resources are not supported yet ({', '.join(sorted(compute_names))}).")

        sole_compute = next(iter(compute_names))
        compute = self.compute[sole_compute]
        if isinstance(compute, SlurmComputeConfig):
            total_nodes = sum(p.nodes for p in compute.node_pools.values())
            pool_names = set(compute.node_pools)
        else:
            # Kubernetes v1: always exactly one implicit node/pool, sized by gpus_per_node.
            total_nodes = 1
            pool_names = set()

        for name, service in self.services.items():
            if isinstance(service, VllmPDServiceConfig):
                part_names = [component_step_name(path) for path, _ in walk_components(name, service)[:-1]]
                taken = sorted(set(part_names) & set(self.services))
                if taken:
                    raise ValueError(
                        f"vllm_pd service '{name}' deploys its tiers as {', '.join(part_names)}, "
                        f"but services already has {', '.join(taken)}. Rename one."
                    )

        for name, service in self.services.items():
            if isinstance(service, DeclarativeServiceConfig):
                continue
            for path, part in walk_components(name, service):
                if (
                    part.health_check is not None
                    and part.health_check.start == "after_components"
                    and not part.components(path)
                ):
                    raise ValueError(
                        f"Service '{path}' sets health_check.start: after_components but has no components."
                    )

        by_variable: dict[str, str] = {}
        for name, service in self.services.items():
            if isinstance(service, DeclarativeServiceConfig):
                continue
            for path, _ in walk_components(name, service):
                first = by_variable.get(bash_var(path))
                if first is not None:
                    if first == path:
                        raise ValueError(
                            f"Component path '{path}' is claimed twice: a top-level service name contains `/` and "
                            "equals the path of another service's component. Rename the service."
                        )
                    raise ValueError(
                        f"Components '{first}' and '{path}' both map to the variable name {bash_var(path)} "
                        f"(exported as GYM_SERVICE_{bash_var(path)}_HOST). "
                        "Rename a service so the names differ in letters or digits, not only in `-`, `_` or `/`."
                    )
                by_variable[bash_var(path)] = path

        for service_name, service in self.deployed_services.items():
            if service.placement is None:
                service.placement = sole_compute
            elif service.placement not in compute_names:
                raise ValueError(
                    f"Service '{service_name}' placement '{service.placement}' does not match any compute resource "
                    f"({', '.join(sorted(compute_names))})."
                )

            if isinstance(service, RayServiceConfig):
                unknown = [pool for pool in service.node_pools if pool not in pool_names]
                if unknown:
                    raise ValueError(
                        f"Service '{service_name}' node_pools {unknown} do not match any node pool of compute "
                        f"'{service.placement}' ({', '.join(sorted(pool_names)) or 'none declared'})."
                    )

            if service.node_pool is not None and service.node_pool not in pool_names:
                raise ValueError(
                    f"Service '{service_name}' node_pool '{service.node_pool}' does not match any node pool of "
                    f"compute '{service.placement}' ({', '.join(sorted(pool_names)) or 'none declared'})."
                )

            if isinstance(service, VllmPDTierConfig) and service.node_pool is None:
                raise ValueError(
                    f"Service '{service_name}' is a prefill/decode tier without a node_pool. Each tier needs nodes "
                    "of its own: the two tiers run side by side and the router addresses each tier by its pool."
                )

            if not isinstance(service, VllmServiceConfig):
                continue

            # A pinned service is sized against its own pool, not the whole job: one node of a
            # ten-node allocation is a single-node deployment with that pool's GPUs, and judging
            # it by the allocation total both mis-builds the command and mis-reports idle GPUs.
            service_pools = (
                {service.node_pool: compute.node_pools[service.node_pool]}
                if service.node_pool is not None and isinstance(compute, SlurmComputeConfig)
                else (compute.node_pools if isinstance(compute, SlurmComputeConfig) else {})
            )
            service_nodes = sum(p.nodes for p in service_pools.values()) or total_nodes
            if isinstance(service, VllmPDTierConfig) and service.server_per_node:
                if service.number_of_instances != 1:
                    raise ValueError(
                        f"Service '{service_name}' runs one server per node (server_per_node), so each node is one "
                        f"instance; number_of_instances must be 1, got {service.number_of_instances}."
                    )
                # Each node serves on its own, so size it as a single-node deployment.
                service_nodes = 1
            if isinstance(service, VllmNodeServiceConfig) and service.server_per_node:
                if service.number_of_instances != 1:
                    raise ValueError(
                        f"Service '{service_name}' runs one server per node (server_per_node), so each node is one "
                        f"instance; number_of_instances must be 1, got {service.number_of_instances}."
                    )
                if service.node_pool is None:
                    raise ValueError(
                        f"Service '{service_name}' runs one server per node (server_per_node) but has no node_pool. "
                        "Pin it to the pool whose nodes should each run a server."
                    )
                if service.use_ray_serve:
                    raise ValueError(
                        f"Service '{service_name}' runs one server per node (server_per_node), which leaves no "
                        "instances for the Ray Serve gateway to route; drop use_ray_serve."
                    )
                service_nodes = 1
                service._node_count = compute.node_pools[service.node_pool].nodes
            if isinstance(compute, SlurmComputeConfig):
                service_gpus = [p.gpus_per_node for p in service_pools.values() if p.gpus_per_node is not None]
            else:
                # Kubernetes v1: no named pools (enforced above), one implicit node/pool.
                service_gpus = [compute.gpus_per_node] if compute.gpus_per_node is not None else []

            is_ray_serve = effective_ray_serve(service, service_nodes, service_gpus)

            if (
                service_nodes > 1
                and service.number_of_instances > 1
                and service.number_of_instances % service_nodes != 0
                and not is_ray_serve
            ):
                raise ValueError(
                    f"Service '{service_name}' has number_of_instances={service.number_of_instances}, which must "
                    f"be evenly divisible by the number of nodes ({service_nodes}) for multi-node data-parallel "
                    "deployment - each node hosts an equal share of the data-parallel replicas."
                )

            from nemo_gym.orchestration.planner import check_capacity

            check_capacity(service_name, service, service_nodes, service_pools, service_gpus, is_ray_serve)

        self._validate_pd_services(compute)

        # A saved config holds the policy binding, and the resolved references, that submit settled.
        saved_config = bool(info.context and info.context.get(SAVED_CONFIG))
        if not saved_config:
            self._reject_pool_variable_references()
        if isinstance(compute, SlurmComputeConfig) and len(compute.node_pools) > 1:
            for service in self.services.values():
                if isinstance(service, VllmServiceConfig) and service.node_pool is None:
                    service._defer_host = True
        for bench_name, benchmark in self.driver.benchmarks.items():
            self._bind_policy(bench_name, benchmark, saved_config=saved_config)
            derived_policy_keys = set(_POLICY_VARS) if saved_config and benchmark.policy_service else set()
            if benchmark.command is not None and benchmark.run.keys() - derived_policy_keys:
                raise ValueError(f"Benchmark '{bench_name}' {_COMMAND_AND_RUN}")
            try:
                benchmark.run, deferred = resolve_service_refs(benchmark.run, self.services)
            except ValueError as e:
                raise ValueError(f"Benchmark '{bench_name}' run config: {e}") from None
            self._deferred_host_services |= deferred
            if not saved_config:
                self._export_policy_vars(benchmark)
        # A saved config holds the resolved references, so the hosts a run needs are read back from its values.
        runs = repr([benchmark.run for benchmark in self.driver.benchmarks.values()])
        self._deferred_host_services |= {
            name
            for name, service in self.services.items()
            if isinstance(service, BaseModelServiceConfig)
            and (service.node_pool is not None or service._defer_host)
            and f"oc.env:{service_host_env_var(name)}" in runs
            and service_host_env_var(name) not in {service_host_env_var(n) for n in self._deferred_host_services}
        }
        check_host_var_collisions(self._deferred_host_services)
        if self._implicit_policies:
            policy = self.driver.benchmarks[self._implicit_policies[0]].policy_service
            warnings.warn(
                f"No `policy_model` in the `run` of {', '.join(f'`{name}`' for name in self._implicit_policies)}, so "
                f"submit bound the only model service, '{policy}', as the policy "
                f"(run.policy_model.responses_api_models.<type>: service:{policy}). "
                "Write `policy_model: {}` in a benchmark's `run` to bind none.",
                stacklevel=2,
            )

        return self

    @model_validator(mode="after")
    def _validate_exports(self) -> "SubmitConfig":
        from nemo_gym.orchestration.exports import validate_exports

        validate_exports(self)
        return self

    @property
    def policy_service(self) -> str | None:
        """The service serving the policy model, taken from the first benchmark that has one."""
        return next((b.policy_service for b in self.driver.benchmarks.values() if b.policy_service), None)

    def _reject_pool_variable_references(self) -> None:
        """Fail on a config that reads the `GYM_POOL_*` variables the batch script exports for node pools.

        They were an internal interface; `service:NAME.host` replaces them. The URLs Gym writes for a
        `server_per_node` policy name them too, and a resolved config submitted again holds those.
        """
        generated = [
            re.compile(
                rf"http://\$\{{oc\.env:GYM_POOL_{re.escape(bash_var(service.node_pool))}_NODE_\d+\}}:{service.port}/v1"
            )
            for service in self.services.values()
            if isinstance(service, VllmNodeServiceConfig) and service.server_per_node and service.node_pool
        ]
        texts = {f"driver.env.{key}": value for key, value in self.driver.env.items()}
        for bench_name, benchmark in self.driver.benchmarks.items():
            texts[f"benchmark '{bench_name}' run"] = repr(benchmark.run)
            texts[f"benchmark '{bench_name}' command"] = benchmark.command or ""
        for where, text in texts.items():
            for url in generated:
                text = url.sub("", text)
            if match := _POOL_VARIABLE.search(text):
                pool = match["pool"]
                on_pool = [
                    name
                    for name, service in self.services.items()
                    if isinstance(service, BaseModelServiceConfig)
                    and service.node_pool is not None
                    and bash_var(service.node_pool) == pool
                ]
                replacement = f"service:{on_pool[0]}.host" if on_pool else "service:<name>.host"
                raise ValueError(
                    f"{where} uses {match[0]}, which was an internal variable of the job script and is no longer "
                    f"available to configs. Reference the service by name instead, e.g. `{replacement}`."
                )

    def _bind_policy(self, bench_name: str, benchmark: BenchmarkRunConfig, *, saved_config: bool) -> None:
        """Settle which service is the benchmark's policy, adding the implicit `policy_model` node if needed.

        A saved config already settled it, except one written before the policy fields were deprecated: its policy
        is found in the translated `policy_model` node.
        """
        if saved_config and benchmark.policy_service:
            return
        node = benchmark.run.get(_POLICY_NODE)
        if node == {}:
            del benchmark.run[_POLICY_NODE]
            return
        if node is not None:
            if not isinstance(node, dict):
                raise ValueError(
                    f"Benchmark '{bench_name}' run config: policy_model must be a mapping, got {node!r}. "
                    + _POLICY_WIRING
                )
            models = node.get("responses_api_models")
            if models is None:
                models = {}
            if not isinstance(models, dict):
                raise ValueError(
                    f"Benchmark '{bench_name}' run config: policy_model.responses_api_models must be a mapping, "
                    f"got {models!r}. " + _POLICY_WIRING
                )
            for model_type, value in models.items():
                if (
                    model_type in SERVER_TYPE_FIELDS
                    and isinstance(value, str)
                    and value.startswith(SERVICE_REF_PREFIX)
                ):
                    name = value[len(SERVICE_REF_PREFIX) :]
                    if "." not in name:
                        benchmark.policy_service, benchmark.policy_model_type = name, model_type
                        break
            return
        if saved_config:
            return
        candidates = [n for n, s in self.services.items() if isinstance(s, BaseModelServiceConfig)]
        if len(candidates) == 1:
            benchmark.policy_service = candidates[0]
            if benchmark.command is None:
                # vllm_model takes a list of URLs, which is what a server_per_node service has.
                policy = self.services[candidates[0]]
                per_node = isinstance(policy, VllmNodeServiceConfig) and policy.server_per_node
                benchmark.policy_model_type = "vllm_model" if per_node else _IMPLICIT_POLICY_TYPE
                self._implicit_policies.append(bench_name)
                benchmark.run[_POLICY_NODE] = {
                    "responses_api_models": {benchmark.policy_model_type: f"{SERVICE_REF_PREFIX}{candidates[0]}"}
                }
        elif len(candidates) > 1 and benchmark.command is not None:
            raise ValueError(
                f"Benchmark '{bench_name}' runs a `command` and services has several model services "
                f"({', '.join(candidates)}). A `command` benchmark has no `run` to name its policy, so keep one model "
                "service in `services`, or run the benchmark through `gym eval run`."
            )
        elif len(candidates) > 1:
            raise ValueError(
                f"Benchmark '{bench_name}' has no policy_model and services has several model services "
                f"({', '.join(candidates)}). Add run.policy_model.responses_api_models.<type>: service:<name>, "
                "or `run.policy_model: {}` if the benchmark's own config declares a complete policy."
            )

    def _export_policy_vars(self, benchmark: BenchmarkRunConfig) -> None:
        """Fill `policy_base_url`, `policy_model_name` and `policy_api_key` for the bound policy, unless set.

        They stay available for configs that use them outside the policy node, and are what a `command`
        benchmark exports as `NEMO_GYM_POLICY_*`. A deployed policy is addressed on localhost, because the
        driver runs on its node; a declarative one by its own URL.
        """
        if benchmark.policy_service is None or benchmark.policy_service not in self.services:
            return
        service = self.services[benchmark.policy_service]
        accessors = service.accessors(benchmark.policy_service)
        per_node = isinstance(service, VllmNodeServiceConfig) and service.server_per_node
        url = (
            accessors.url
            if per_node or isinstance(service, DeclarativeServiceConfig)
            else f"http://localhost:{accessors.port}/v1"
        )
        for key, value in zip(_POLICY_VARS, (url, accessors.model, accessors.api_key)):
            benchmark.run.setdefault(key, value)

    @property
    def runtime_api_key_vars(self) -> list[str]:
        """Driver env vars that a `runtime:` api_key of a declarative service is read from, for the services a
        benchmark's `run` uses; the executor exports each one to the driver from the job's own environment."""
        runs = repr([benchmark.run for benchmark in self.driver.benchmarks.values()])
        return sorted(
            {
                var
                for service in self.services.values()
                if isinstance(service, DeclarativeServiceConfig)
                and (var := service.runtime_api_key_var) is not None
                and f"oc.env:{var}" in runs
            }
        )

    @property
    def deferred_host_services(self) -> list[str]:
        """Pinned services whose hostname a `service:` reference needs; the executor exports each one's
        `service_host_env_var` to the driver."""
        return sorted(self._deferred_host_services)

    def _validate_pd_services(self, compute: "ComputeConfig") -> None:
        pools = list(compute.node_pools) if isinstance(compute, SlurmComputeConfig) else []

        for name, pd in self.services.items():
            if not isinstance(pd, VllmPDServiceConfig):
                continue

            prefill_name, decode_name = (component_step_name(f"{name}/{key}") for key in pd.components(name))
            if pd.prefill.data_parallel_rpc_port == pd.decode.data_parallel_rpc_port:
                raise ValueError(
                    f"Services '{prefill_name}' and '{decode_name}' share data_parallel_rpc_port "
                    f"{pd.prefill.data_parallel_rpc_port}. Each tier binds the port on its own hosts, so the two "
                    "tiers need different ones."
                )

            # The driver reaches the router over localhost from the allocation's first node.
            if pd.node_pool is not None and pools and pd.node_pool != pools[0]:
                raise ValueError(
                    f"vllm_pd service '{name}' pins its router to node_pool '{pd.node_pool}', but the driver reaches "
                    f"it over localhost and runs on the first node. Pin it to '{pools[0]}' or leave node_pool unset."
                )
