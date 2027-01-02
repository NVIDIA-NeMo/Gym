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

import copy
import os
import re
import shlex
import warnings
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, Literal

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

from nemo_gym.config.secret_utils import MASKED_VALUE, mask_url_passwords
from nemo_gym.orchestration.executors.script_templates import bash_var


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


class HealthCheckConfig(_StrictModel):
    path: str = "/health"
    # port defaults to None so VllmServiceConfig can fill it from service.port when omitted.
    port: int | None = None
    timeout_seconds: int = 60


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


class BaseModelServiceConfig(BaseServiceConfig):
    """Base for services that serve a model and can be wired as the policy model."""

    model: str
    port: int = 8000
    served_model_name: str | None = None


class VllmServiceConfig(BaseModelServiceConfig):
    type: Literal["vllm"]
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    trust_remote_code: bool = False
    number_of_instances: int = 1
    use_ray_serve: bool = False
    reasoning_parser: str | None = Field(default=None, min_length=1)
    tool_call_parser: str | None = Field(default=None, min_length=1)
    enable_auto_tool_choice: bool | None = None
    max_model_len: int | None = Field(default=None, gt=0)
    chat_template: str | None = Field(default=None, min_length=1)
    # Raw extra flags appended verbatim to `vllm serve` (e.g. "--max-model-len 8192").
    extra_args: str = ""
    # Port the data-parallel ranks of a multi-node service coordinate on.
    data_parallel_rpc_port: int = 13345

    def serving_args(self) -> list[str]:
        """Render the typed arguments exactly once for each deployment backend."""
        args = []
        for name in ("reasoning_parser", "tool_call_parser", "max_model_len", "chat_template"):
            if (value := getattr(self, name)) is not None:
                args.extend(["--" + name.replace("_", "-"), str(value)])
        if self.enable_auto_tool_choice:
            args.append("--enable-auto-tool-choice")
        return args

    @field_validator("number_of_instances")
    @classmethod
    def _validate_number_of_instances(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"number_of_instances must be >= 1, got {v}")
        return v

    @model_validator(mode="after")
    def _default_health_check(self) -> "VllmServiceConfig":
        # vLLM always exposes /health on its serving port; set it automatically
        # so the sbatch script gets a health check without the user having to repeat the port.
        if self.health_check is None:
            self.health_check = HealthCheckConfig(port=self.port, timeout_seconds=1800)
        else:
            if self.health_check.port is None:
                self.health_check.port = self.port
            if "timeout_seconds" not in self.health_check.model_fields_set:
                self.health_check.timeout_seconds = 1800
        return self

    @model_validator(mode="after")
    def _validate_serving_args(self) -> "VllmServiceConfig":
        if self.serving_args() or self.enable_auto_tool_choice is not None:
            flags = {arg.partition("=")[0].replace("_", "-") for arg in shlex.split(self.extra_args)}
            for name in (
                "reasoning_parser",
                "tool_call_parser",
                "enable_auto_tool_choice",
                "max_model_len",
                "chat_template",
            ):
                flag = "--" + name.replace("_", "-")
                if name == "enable_auto_tool_choice" and self.enable_auto_tool_choice is not None:
                    if "--no-enable-auto-tool-choice" in flags:
                        raise ValueError("Remove --no-enable-auto-tool-choice from extra_args.")
                if getattr(self, name) is not None and flag in flags:
                    raise ValueError(f"Set {name} only once. Remove {flag} from extra_args.")
            if self.enable_auto_tool_choice and not self.tool_call_parser and "--tool-call-parser" not in flags:
                raise ValueError("enable_auto_tool_choice requires tool_call_parser")
        return self


class VllmNodeServiceConfig(VllmServiceConfig):
    server_per_node: bool = False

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


# Set on the vllm_pd service, never on a tier: the service derives each tier's value.
_PD_SERVICE_ONLY_FIELDS = ("server_per_node", "nixl_side_channel_port")
_DECODE_NIXL_PORT_OFFSET = 1


class VllmPDServiceConfig(BaseModelServiceConfig):
    """Prefill/decode disaggregated vLLM: two tiers behind a vllm-router.

    Deployed as three services named `<name>-prefill`, `<name>-decode` and `<name>`
    (the router); `driver.policy_model` names the router.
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

    def tiers(self, name: str) -> dict[str, VllmPDTierConfig]:
        return {f"{name}-prefill": self._tiers["prefill"], f"{name}-decode": self._tiers["decode"]}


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


# Discriminated union keyed on `type`; Pydantic rejects unknown type values at parse time.
ServiceConfig = Annotated[
    Annotated[VllmNodeServiceConfig, Tag("vllm")]
    | Annotated[RayServiceConfig, Tag("ray")]
    | Annotated[VllmPDServiceConfig, Tag("vllm_pd")],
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


# Names env_file may not re-read: Bash and Slurm act on them, and a leading `_` marks the job script's own variables.
# Bash evaluates some assignments (`RANDOM='x[$(cmd)]'` runs cmd), so a value read into one could run a command.
_ENV_FILE_RESERVED_PREFIXES = ("_", "BASH", "SLURM_", "SBATCH_", "SRUN_")
_SHELL_VARIABLES = frozenset(
    """
    CDPATH CHILD_MAX COLUMNS COMPREPLY COMP_CWORD COMP_KEY COMP_LINE COMP_POINT COMP_TYPE COMP_WORDBREAKS COMP_WORDS
    COPROC DIRSTACK EMACS ENV EPOCHREALTIME EPOCHSECONDS EUID EXECIGNORE FCEDIT FIGNORE FUNCNAME FUNCNEST GLOBIGNORE
    GLOBSORT GROUPS HISTCMD HISTCONTROL HISTFILE HISTFILESIZE HISTIGNORE HISTSIZE HISTTIMEFORMAT HOME HOSTFILE HOSTNAME
    HOSTTYPE IFS IGNOREEOF INPUTRC INSIDE_EMACS LANG LC_ALL LC_COLLATE LC_CTYPE LC_MESSAGES LC_NUMERIC LC_TIME LINENO
    LINES MACHTYPE MAIL MAILCHECK MAILPATH MAPFILE OLDPWD OPTARG OPTERR OPTIND OSTYPE PATH PIPESTATUS POSIXLY_CORRECT
    PPID PROMPT_COMMAND PROMPT_DIRTRIM PS0 PS1 PS2 PS3 PS4 PWD RANDOM READLINE_ARGUMENT READLINE_LINE READLINE_MARK
    READLINE_POINT REPLY SECONDS SHELL SHELLOPTS SHLVL SRANDOM TIMEFORMAT TMOUT TMPDIR UID histchars
    """.split()
)


class SlurmComputeConfig(BaseComputeConfig):
    type: Literal["slurm"]
    account: str
    hostname: str | None = None  # None means we're already on the login node; skip SSH.
    # Submit-side variables explicitly exported before sbatch, without writing values
    # into job.sh or the resolved config. Runtime-only Slurm variables stay untouched.
    forward_env: list[str] = []
    # A file on the cluster that every job of the run re-reads the forward_env variables from when it starts, so a
    # value changed there after submit, such as a rotated key, reaches the next job of the chain.
    env_file: str | None = None

    @field_validator("forward_env")
    @classmethod
    def _validate_forward_env(cls, names: list[str]) -> list[str]:
        for name in names:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError(f"Invalid forward_env variable name: {name!r}")
        return names

    @field_validator("env_file")
    @classmethod
    def _validate_env_file(cls, path: str | None) -> str | None:
        if path is not None and not path.startswith("/"):
            raise ValueError(f"env_file must be an absolute path on the cluster: {path!r}")
        return path

    walltime: str | None = None
    node_pools: dict[str, NodePool] = {}
    extra_args: dict[str, str] = {}  # Job-level #SBATCH directives (e.g. --comment, --mail-user).
    # Snapshot every node's Lustre metadata request counters at each phase of a benchmark's job into
    # `<benchmark dir>/logs/lustre-md-stats-<slurm job id>.tsv`; `gym eval lustre-stats` reads it.
    lustre_md_stats: bool = False

    @model_validator(mode="after")
    def _env_file_reads_forwarded_names(self) -> "SlurmComputeConfig":
        if self.env_file is None:
            return self
        if not self.forward_env:
            raise ValueError("env_file is re-read only for the forward_env variables; list them in forward_env.")
        reserved = sorted(
            name
            for name in set(self.forward_env)
            if name in _SHELL_VARIABLES or name.startswith(_ENV_FILE_RESERVED_PREFIXES)
        )
        if reserved:
            raise ValueError(
                f"env_file cannot re-read {', '.join(reserved)}: Bash, Slurm or the job script itself uses these names."
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_options(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Unset, the saved config is the one a launcher without these fields writes and can read back.
        data = handler(self)
        if not self.lustre_md_stats:
            data.pop("lustre_md_stats", None)
        if self.env_file is None:
            data.pop("env_file", None)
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


def iter_run_overrides(run: Mapping[str, object], prefix: str = "") -> Iterator[tuple[str, object]]:
    """Yield every override as a dotted path and raw value, including repeated paths."""
    for key, value in run.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from iter_run_overrides(value, full_key)
        else:
            yield full_key, value


class BenchmarkRunConfig(_StrictModel):
    # Hydra overrides forwarded to `gym eval prepare`. Flattened to +key=value tokens.
    prepare: dict[str, Any] = {}
    # Hydra overrides forwarded to `gym eval run`. policy_model wiring is injected here at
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
    # Shell script the driver runs INSTEAD of `gym eval run`, for a benchmark whose
    # harness is not Gym's own runner -- one that provisions external machines and
    # drives Gym from there, for instance. `prepare` still runs first, and the
    # driver exports NEMO_GYM_BENCH_DIR for both native and command benchmarks, using
    # the bound run directory rather than the host working-directory alias. Command
    # benchmarks additionally receive the policy's base URL, model name and
    # API key (when driver.policy_model is set) so the script can reach the served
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


# A query parameter's value in a URL, which may carry a credential (`?api_key=...`).
_URL_QUERY_VALUE = re.compile(r"(?P<name>[?&][^=&#\s]*=)[^&#\s]*")


def _without_url_credentials(value: Any) -> Any:
    """`value` with the user-info password and every query value of each URL in it masked, also inside a list."""
    if isinstance(value, str):
        return _URL_QUERY_VALUE.sub(rf"\g<name>{MASKED_VALUE}", mask_url_passwords(value))
    if isinstance(value, (list, tuple)):
        return [_without_url_credentials(item) for item in value]
    return value


def _shown_policy_value(key: str, value: Any) -> str:
    """A policy run value as a conflict message shows it, with no credential: an API key is never printed, and a
    URL keeps neither its password nor its query values."""
    return "<redacted>" if key == "policy_api_key" else repr(_without_url_credentials(value))


class GymInstallConfig(_StrictModel):
    repo: str = "https://github.com/NVIDIA-NeMo/gym"
    ref: str  # Git tag or commit hash.


class RemoteEndpointConfig(_StrictModel):
    """A hosted policy. The API key is read only by the running driver."""

    base_url: str = Field(pattern=r"^https?://[^\s@?#]+$")
    model: str = Field(min_length=1)
    api_key_env: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")


class DriverConfig(_HostEnvRefs, _StrictModel):
    container: str = "python:3.12"
    gym_install: GymInstallConfig | None = None
    # Name of a service in `services:` to use as the policy model. When set, injects
    # policy_base_url/policy_model_name/policy_api_key into each benchmark's run config.
    policy_model: str | None = None
    remote_endpoint: RemoteEndpointConfig | None = None
    # Host in the injected policy_base_url. localhost suits clients on the driver's
    # node; an agent in a remote sandbox needs an address it can route to, e.g.
    # "${oc.env:HEAD_NODE_IP}", resolved when the driver runs.
    policy_host: str = "localhost"
    # Which responses_api_models asset serves as the policy, passed as
    # `--model-type`. Not every benchmark wants the same one: Gym permits exactly
    # one entry under `policy_model.responses_api_models`, so composing
    # openai_model against a benchmark that ships its own vllm_model policy (e.g.
    # lmarena_v3) fails validation with "Dictionary should have at most 1 item
    # after validation, not 2", and overrides keyed on `vllm_model.*` land on a
    # server that was never composed. Set to "" to compose no policy model config
    # at all, for a benchmark whose own config already declares a complete one.
    policy_model_type: str = "openai_model"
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

    @property
    def deployed_services(self) -> dict[str, ServiceConfig]:
        """`services` with each vllm_pd service expanded into its two tiers and its router."""
        deployed: dict[str, ServiceConfig] = {}
        for name, service in self.services.items():
            if isinstance(service, VllmPDServiceConfig):
                deployed.update(service.tiers(name))
            deployed[name] = service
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

        # An unspecified GPU allocation may still include GPUs. Only disable on explicit zero or a hosted job.
        if isinstance(compute, SlurmComputeConfig):
            cpu_only = bool(compute.node_pools) and all(
                pool.gpus_per_node == 0 for pool in compute.node_pools.values()
            )
        else:
            cpu_only = compute.gpus_per_node == 0
        if cpu_only or not self.services:
            self.otel.gpu_metrics_port = None
            self.otel.vllm_traces = False
        if not self.otel.remote_export and "gym_span_groups" not in self.otel.model_fields_set:
            # A pinned driver may predate the diagnostics preset and ignore an unknown name.
            self.otel.gym_span_groups = "default,per_rollout,sandbox"

        for name, service in self.services.items():
            if isinstance(service, VllmPDServiceConfig):
                taken = sorted(set(service.tiers(name)) & set(self.services))
                if taken:
                    raise ValueError(
                        f"vllm_pd service '{name}' deploys its tiers as {', '.join(service.tiers(name))}, "
                        f"but services already has {', '.join(taken)}. Rename one."
                    )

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

            self._validate_vllm_gpu_footprint(
                service_name, service, service_nodes, service_pools, service_gpus, is_ray_serve
            )

        self._validate_pd_services(compute)

        # A saved command may keep only the keys the policy block below derived at submit, from a model service.
        saved_config = bool(info.context and info.context.get(SAVED_CONFIG))
        policy_service = self.services.get(self.driver.policy_model or "")
        endpoint = self.driver.remote_endpoint
        if endpoint is not None and self.driver.policy_model is not None:
            raise ValueError("Choose either driver.remote_endpoint or driver.policy_model")
        if isinstance(policy_service, VllmServiceConfig) and policy_service.reasoning_parser:
            if "policy_model_type" not in self.driver.model_fields_set:
                self.driver.policy_model_type = "vllm_model"
            parser_key = "policy_model.responses_api_models.vllm_model.uses_reasoning_parser"
            false_values = {"false", "0", "no", "off", "f", "n"}
            for name, bench in self.driver.benchmarks.items():
                # A leading + produces Hydra's ++ override. Quoted strings reach the model's bool field too.
                if any(
                    key.removeprefix("+") == parser_key
                    and (value == 0 or str(value).strip().strip("'\"").lower() in false_values)
                    for key, value in iter_run_overrides(bench.run)
                ):
                    raise ValueError(
                        f"Benchmark {name!r} disables uses_reasoning_parser but the service sets reasoning_parser"
                    )
        derived_policy_keys = (
            {"policy_base_url", "policy_model_name", "policy_api_key"}
            if saved_config and (isinstance(policy_service, BaseModelServiceConfig) or endpoint is not None)
            else set()
        )
        for bench_name, benchmark in self.driver.benchmarks.items():
            if benchmark.command is not None and benchmark.run.keys() - derived_policy_keys:
                raise ValueError(f"Benchmark '{bench_name}' {_COMMAND_AND_RUN}")

        policy_run = None
        if endpoint is not None:
            policy_run = {
                "policy_base_url": endpoint.base_url,
                "policy_model_name": endpoint.model,
                "policy_api_key": "${oc.env:" + endpoint.api_key_env + "}",
            }
        if self.driver.policy_model is not None:
            if self.driver.policy_model not in self.services:
                raise ValueError(
                    f"driver.policy_model '{self.driver.policy_model}' does not match any service "
                    f"({', '.join(sorted(self.services))})."
                )
            service = self.services[self.driver.policy_model]
            if isinstance(service, BaseModelServiceConfig):
                if isinstance(service, VllmNodeServiceConfig) and service.server_per_node:
                    policy_base_url = service.node_urls(compute.node_pools[service.node_pool].nodes)
                else:
                    policy_base_url = f"http://{self.driver.policy_host}:{service.port}/v1"
                policy_run = {
                    "policy_base_url": policy_base_url,
                    "policy_model_name": service.served_model_name or service.model,
                    # vLLM doesn't require auth; dummy key satisfies clients that require the header.
                    "policy_api_key": "dummy",  # pragma: allowlist secret
                }
        if policy_run is not None:
            owner = "driver.remote_endpoint" if endpoint is not None else "driver.policy_model"
            # A config that went through this block once (a saved config, or a resolved one submitted again)
            # holds the keys it wrote; a key with the value it would write again is accepted as it is, and only
            # a value that differs conflicts.
            for bench_name, benchmark in self.driver.benchmarks.items():
                conflicts = [k for k, v in policy_run.items() if k in benchmark.run and benchmark.run[k] != v]
                if conflicts:
                    differing = "; ".join(
                        f"{k}={_shown_policy_value(k, benchmark.run[k])} in the run, "
                        f"{_shown_policy_value(k, policy_run[k])} from {owner}"
                        for k in conflicts
                    )
                    raise ValueError(
                        f"Benchmark '{bench_name}' run config already sets {conflicts} "
                        f"but {owner} is also set ({differing}). Remove one."
                    )
                # Custom commands have no Hydra resolver. The driver shell reads the key in its container.
                benchmark.run.update(copy.deepcopy(policy_run))
                if endpoint is not None and benchmark.command is not None:
                    benchmark.run.pop("policy_api_key")

        return self

    @model_validator(mode="after")
    def _validate_exports(self) -> "SubmitConfig":
        from nemo_gym.orchestration.exports import validate_exports

        validate_exports(self)
        return self

    def _validate_pd_services(self, compute: "ComputeConfig") -> None:
        pools = list(compute.node_pools) if isinstance(compute, SlurmComputeConfig) else []

        for name, pd in self.services.items():
            if not isinstance(pd, VllmPDServiceConfig):
                continue

            prefill_name, decode_name = pd.tiers(name)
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

    def _validate_vllm_gpu_footprint(
        self,
        service_name: str,
        service: "VllmServiceConfig",
        total_nodes: int,
        node_pools: dict[str, "NodePool"],
        gpus_per_node_values: list[int],
        is_ray_serve: bool,
    ) -> None:
        if not gpus_per_node_values:
            return

        max_gpus_per_node = max(gpus_per_node_values)
        tp_pp = service.tensor_parallel_size * service.pipeline_parallel_size

        if total_nodes > 1 and is_ray_serve:
            # Ray Serve's placement-group scheduler packs the aggregate footprint across the cluster.
            gpus_needed = tp_pp * service.number_of_instances
            gpus_available = sum(pool.nodes * pool.gpus_per_node for pool in node_pools.values() if pool.gpus_per_node)
            footprint = (
                f"tensor_parallel_size={service.tensor_parallel_size} x "
                f"pipeline_parallel_size={service.pipeline_parallel_size} x "
                f"number_of_instances={service.number_of_instances} (ray_serve gateway)"
            )
            scope = f"the total GPUs across all nodes ({gpus_available})"
        elif total_nodes > 1 and service.number_of_instances > 1:
            # Multi-node data-parallel: each node runs its own equal share of the replicas with
            # local tensor/pipeline parallelism (see _build_vllm_multi_instance_multi_node_command);
            # the per-node share, not the total footprint, has to fit in that node's GPU count.
            instances_per_node = service.number_of_instances // total_nodes
            gpus_needed = tp_pp * instances_per_node
            gpus_available = max_gpus_per_node
            footprint = (
                f"{instances_per_node} local replica(s) per node (number_of_instances="
                f"{service.number_of_instances} / {total_nodes} nodes) x tensor_parallel_size="
                f"{service.tensor_parallel_size} x pipeline_parallel_size={service.pipeline_parallel_size}"
            )
            scope = f"a single node's gpus_per_node ({max_gpus_per_node})"
        elif total_nodes > 1:
            # Single instance's TP/PP footprint spans the whole allocation via the ray backend.
            gpus_needed = tp_pp
            gpus_available = sum(pool.nodes * pool.gpus_per_node for pool in node_pools.values() if pool.gpus_per_node)
            footprint = (
                f"tensor_parallel_size={service.tensor_parallel_size} x "
                f"pipeline_parallel_size={service.pipeline_parallel_size}"
            )
            scope = f"the total GPUs across all nodes ({gpus_available})"
        else:
            gpus_needed = tp_pp * service.number_of_instances
            gpus_available = max_gpus_per_node
            footprint = (
                f"tensor_parallel_size={service.tensor_parallel_size} x "
                f"pipeline_parallel_size={service.pipeline_parallel_size} x "
                f"number_of_instances={service.number_of_instances}"
            )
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
