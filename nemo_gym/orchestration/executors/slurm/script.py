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
import re
import shlex
from pathlib import Path
from typing import Any

from nemo_gym.artifacts.exporters import exporter_extras
from nemo_gym.artifacts.run_files import ARTIFACTS_DIRNAME, EXPORTS_DIRNAME, MODEL_CALLS_DIRNAME
from nemo_gym.config.global_config import MODEL_CALL_CAPTURE_DIR_KEY_NAME, OBSERVABILITY_ENABLED_KEY_NAME
from nemo_gym.data.gitlab_utils import gitlab_storage_extras
from nemo_gym.eval.recovery.markers import DRIVER_FAILURE_ENV
from nemo_gym.orchestration.api import (
    RUNTIME_ENV_PREFIX,
    BenchmarkRunConfig,
    NodePool,
    RayServiceConfig,
    ServiceConfig,
    SlurmComputeConfig,
    SubmitConfig,
    VllmNodeServiceConfig,
    VllmPDServiceConfig,
    VllmPDTierConfig,
    VllmServiceConfig,  # used in _BUILDERS dispatch table
    effective_ray_serve,
)
from nemo_gym.orchestration.executors.otel import (
    COLLECTOR_DIR,
    COLLECTOR_FILE_SIGNALS,
    COLLECTOR_GRPC_PORT_ENV,
    COLLECTOR_HEALTH_PORT,  # noqa: F401  # still importable from here, as before the per-job ports
    COLLECTOR_HEALTH_PORT_ENV,
    COLLECTOR_HEALTHY_BODY,
    COLLECTOR_HTTP_PORT_ENV,
    COLLECTOR_LOCAL_DIR_ENV,
    COLLECTOR_LOCAL_DIR_PREFIX,
    COLLECTOR_PORT_RANGE,
    COLLECTOR_SERVICE_NAME,
    FINAL_SCRAPE_GRACE_SECONDS,
    FIXED_COLLECTOR_PORTS,
    GYM_TELEMETRY_EXTRA,
    SHUTDOWN_WAIT_SECONDS,
    collector_config_path,
    driver_telemetry_env,
    gym_telemetry_active,
    otel_active,
    vllm_traces_env,
    vllm_traces_flag,
)
from nemo_gym.orchestration.executors.script_templates import (
    ENSURE_RAY_INSTALLED,
    EVAL_SUCCEEDED_MARKER_ENV,
    TELEMETRY_FLUSH_ENV,
    bash_var,
    escape_for_single_quoted_block,
    render_driver_entrypoint,
    render_export_tail,
    render_gym_cmd,
    render_health_check,
    render_lustre_md_stats_prelude,
    render_ray_prelude,
    render_vllm_ray_symmetric_run,
    render_write_file_from_base64,
)
from nemo_gym.orchestration.executors.slurm.lustre_md_stats import (
    DRIVER_END,
    END,
    SERVICES_READY,
    START,
    STATS_FILE_PREFIX,
    STATS_FILE_SUFFIX,
)
from nemo_gym.orchestration.executors.slurm.resume_script import (
    DRIVER_FAILURE_NAME,
    KEEP_BUDGET_ENV,
    RESUBMIT_ENV,
    _walltime_to_seconds,
    render_resume_epilogue,
    render_resume_prologue,
)
from nemo_gym.orchestration.executors.utils import flatten_export_args, flatten_run_args, render_target_args
from nemo_gym.orchestration.exports import effective_exports, export_install_extras, export_run_settings
from nemo_gym.orchestration.jobs import (
    EVAL_SUCCEEDED_FILENAME,
    LOGS_DIRNAME,
    ROLLOUTS_FILENAME,
    TELEMETRY_FLUSH_FILENAME,
    LogSource,
)


_SCRIPT_TEMPLATE = """\
#!/bin/bash
{directives}

{resume_prologue}

{ray_prelude}

{service_commands}

{health_checks}

{prepare_command}

{driver_command}
"""


def _render_directives(compute: SlurmComputeConfig, remote_bench_dir: Path, benchmark_name: str) -> str:
    lines = []
    lines.append(f"#SBATCH --job-name=gym-{benchmark_name}")
    lines.append(f"#SBATCH --account={compute.account}")
    if compute.walltime:
        lines.append(f"#SBATCH --time={compute.walltime}")
    # --chdir sets the batch script's cwd on the HOST, so srun --output=logs/... resolves there.
    # Container-side cwd is set separately per step (see driver_workdir_flag).
    lines.append(f"#SBATCH --chdir={remote_bench_dir}")
    for key, val in compute.extra_args.items():
        lines.append(f"#SBATCH --{key}={val}")
    lines.extend(_render_pool_directives(compute.node_pools))
    return "\n".join(lines)


def _pool_directive(pools: dict[str, NodePool], attribute: str) -> Any:
    """The one value every pool agrees on for `attribute`.

    A plain sbatch job takes a single --partition/--ntasks-per-node/--gpus-per-node
    for the whole allocation, so pools that disagree cannot both be honoured. Slurm
    would silently apply whichever directive came last; say so instead.
    """
    values = {getattr(pool, attribute) for pool in pools.values()}
    if len(values) > 1:
        named = ", ".join(f"{name}={getattr(pool, attribute)!r}" for name, pool in pools.items())
        raise ValueError(
            f"Node pools disagree on {attribute} ({named}). One Slurm job takes a single value for the whole "
            "allocation; split the run or make the pools agree."
        )
    return next(iter(values))


def _render_pool_directives(pools: dict[str, NodePool]) -> list[str]:
    """One set of directives for the whole allocation, not one per pool.

    Pools divide an allocation between services (see _pool_offsets); they are not
    separate Slurm requests. Emitting --nodes per pool made every pool but the last
    a no-op, so a two-pool job asked for one pool's nodes while the rest of the
    executor sized itself on the sum.
    """
    if not pools:
        return []
    lines = [
        f"#SBATCH --partition={_pool_directive(pools, 'partition')}",
        f"#SBATCH --nodes={sum(pool.nodes for pool in pools.values())}",
        f"#SBATCH --ntasks-per-node={_pool_directive(pools, 'ntasks_per_node')}",
    ]
    gpus_per_node = _pool_directive(pools, "gpus_per_node")
    if gpus_per_node is not None:
        lines.append(f"#SBATCH --gpus-per-node={gpus_per_node}")
    extra_args: dict[str, str] = {}
    for name, pool in pools.items():
        for key, val in pool.extra_args.items():
            if extra_args.setdefault(key, val) != val:
                raise ValueError(
                    f"Node pool {name!r} sets extra_args[{key!r}]={val!r}, which conflicts with another pool's "
                    f"{extra_args[key]!r}. #SBATCH directives apply to the whole allocation."
                )
    lines.extend(f"#SBATCH --{key}={val}" for key, val in extra_args.items())
    return lines


_VALID_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_env_key(key: str) -> None:
    if not _VALID_ENV_KEY.match(key):
        raise ValueError(f"Invalid environment variable name: {key!r}")


def _resolve_env(env: dict[str, str]) -> str:
    """Return an 'env K=V ...' prefix string (trailing space) scoped to a single command, or '' if empty.

    A `runtime:VAR` value (see resolve_env_dict in api.py) is emitted as an unquoted `K=$VAR`
    shell reference instead of a literal, so it's resolved from the job's own environment when
    the command actually runs on the compute node, rather than baked in at script-generation time.
    """
    if not env:
        return ""
    for k in env:
        _validate_env_key(k)
    pairs = " ".join(
        f"{k}=${{{v[len(RUNTIME_ENV_PREFIX) :]}}}" if v.startswith(RUNTIME_ENV_PREFIX) else f"{k}={shlex.quote(v)}"
        for k, v in env.items()
    )
    return f"env {pairs} "


# The file is read as data, never run. A line is `NAME=value`, optionally after `export`; the value loses its
# surrounding spaces and one pair of matching quotes. The last line that sets a name wins.
_ENV_FILE_READ_TEMPLATE = """\
# --- Re-read forwarded variables from compute.env_file ---
# Match names case-sensitively and trace no value, whatever shell options the job inherited; both come back below.
_gym_env_nocase=; shopt -q nocasematch && _gym_env_nocase=1
shopt -u nocasematch
_gym_env_trace=; [[ $- == *x* ]] && _gym_env_trace=1
{{ set +x; }} 2>/dev/null
_gym_env_file={path}
if [[ -f "$_gym_env_file" && -r "$_gym_env_file" ]]; then
    _gym_env_read=
    while IFS= read -r _gym_env_line || [[ -n "$_gym_env_line" ]]; do
        _gym_env_line=${{_gym_env_line#"${{_gym_env_line%%[![:space:]]*}}"}}
        _gym_env_line=${{_gym_env_line%"${{_gym_env_line##*[![:space:]]}}"}}
        if [[ $_gym_env_line == export[[:space:]]* ]]; then
            _gym_env_line=${{_gym_env_line#export}}
            _gym_env_line=${{_gym_env_line#"${{_gym_env_line%%[![:space:]]*}}"}}
        fi
        [[ $_gym_env_line == *=* ]] || continue
        _gym_env_name=${{_gym_env_line%%=*}}
        case $_gym_env_name in
            {names}) ;;
            *) continue ;;
        esac
        _gym_env_value=${{_gym_env_line#*=}}
        _gym_env_value=${{_gym_env_value#"${{_gym_env_value%%[![:space:]]*}}"}}
        if [[ ${{#_gym_env_value}} -gt 1 && ( $_gym_env_value == \\"*\\" || $_gym_env_value == \\'*\\' ) ]]; then
            _gym_env_value=${{_gym_env_value:1:${{#_gym_env_value}}-2}}
        fi
        export "$_gym_env_name=$_gym_env_value"
        [[ " $_gym_env_read " == *" $_gym_env_name "* ]] || _gym_env_read+=" $_gym_env_name"
    done < "$_gym_env_file"
    if [[ -n "$_gym_env_read" ]]; then
        echo "Re-read from $_gym_env_file:$_gym_env_read"
    else
        echo "WARNING: $_gym_env_file sets none of the forwarded variables; this job keeps the values it started with."
    fi
else
    echo "WARNING: cannot read $_gym_env_file; this job keeps the forwarded values it started with."
fi
[[ -z "$_gym_env_nocase" ]] || shopt -s nocasematch
[[ -z "$_gym_env_trace" ]] || set -x
unset _gym_env_file _gym_env_line _gym_env_name _gym_env_value _gym_env_read _gym_env_nocase _gym_env_trace"""


def _render_env_file_read(compute: SlurmComputeConfig) -> str:
    """Re-export the forward_env variables from `compute.env_file`, or '' without one.

    It runs first in every job of the run, chain segments and judge jobs included, so a value changed in the file
    after submit reaches the next job, while one the file does not set keeps the value the job started with.
    """
    if compute.env_file is None:
        return ""
    return _ENV_FILE_READ_TEMPLATE.format(
        path=shlex.quote(compute.env_file), names="|".join(sorted(set(compute.forward_env)))
    )


# Every srun step of a job writes one log per job, in the job directory. This is the one place that
# layout is written down: the `--output` flags in the job script and the LogSource entries planned
# for the record both come from `log_path`, so the two cannot disagree.
LOG_DIR = "logs"
DRIVER_STEP = "driver"
# Left in a planned LogSource: the scheduler's job id is not known until the job is queued.
JOB_ID_PLACEHOLDER = "{job_id}"
_RUNTIME_JOB_ID = "$SLURM_JOB_ID"


def log_path(step: str, job_id: str) -> str:
    """The log of srun step `step` in job `job_id`, relative to the job directory.

    A resumed job keeps the job directory and gets a new job id, so it keeps the previous job's logs.
    """
    return f"{LOG_DIR}/{step}-{job_id}.log"


def _render_service_command(
    name: str,
    container: str | None,
    command: str,
    env: dict[str, str] | None = None,
    mounts: list[str] | None = None,
    nodes: int | None = None,
    ntasks: int | None = None,
    pre_command: str = "",
    workdir: str | None = None,
    single_node: bool = False,
    nodelist: str | None = None,
    end_step_on_task_exit: bool = True,
    *,
    account: str | None = None,
) -> str:
    var = bash_var(name)
    env_prefix = _resolve_env(env) if env else ""
    if single_node:
        # Pin to one node of a multi-node allocation; without it srun fans the step out to every node.
        node_flags = " --nodes=1 --ntasks=1"
    else:
        node_flags = f" --nodes={nodes} --ntasks={ntasks}" if (nodes is not None and nodes > 1) else ""
    # --nodelist names the exact hosts. --relative is only a starting point Slurm may
    # move off when that node's resources are taken, landing a service on the wrong node.
    if nodelist is not None:
        node_flags = f' --nodelist="${{{nodelist}}}" --nodes={nodes} --ntasks={ntasks}'
    mounts_flag = f" --container-mounts={','.join(shlex.quote(m) for m in mounts)}" if mounts else ""
    workdir_flag = f" --container-workdir={shlex.quote(workdir)}" if workdir else ""
    if pre_command:
        # Wrapped in one shell so export/unset statements in pre_command are
        # visible to the exec'd command; shlex.quote keeps the whole thing one
        # word, so it can't interfere with --container-mounts/-image parsing
        # regardless of what pre_command contains.
        command = f"bash -c {shlex.quote(pre_command + chr(10) + 'exec ' + command)}"
    # --overlap lets this step share the allocation with other concurrent steps (driver + services).
    # --no-container-mount-home avoids polluting the container with host home directory contents.
    # PID is captured so the health check can detect early service death.
    # Without a container the command runs directly on the node: no image, mounts or workdir flags.
    # $SLURM_JOB_ID suffixes the log so a resumed job (same job dir, new job id) keeps the previous log.
    container_flags = (
        f" --no-container-mount-home{mounts_flag}{workdir_flag} --container-image={shlex.quote(container)}"
        if container is not None
        else ""
    )
    # --kill-on-bad-exit and --wait end the whole step within a second when any one of its tasks exits, whatever the
    # cluster's KillOnBadExit and WaitTime defaults, so a multi-task service (vllm_pd tiers, Ray workers) cannot
    # lose a task while its srun stays alive and the driver's watch sees nothing.
    step_flags = " --kill-on-bad-exit=1 --wait=1" if end_step_on_task_exit else ""
    # Some sites validate each step against the user default account unless it is explicit.
    # Use the owning allocation account consistently for services, telemetry and drivers.
    account_flag = f" --account={shlex.quote(account)}" if account else ""
    return (
        f"# service: {name}\n"
        f"{env_prefix}srun --overlap{node_flags}{container_flags}{step_flags}{account_flag}"
        f" --output={log_path(name, _RUNTIME_JOB_ID)} {command} &\n"
        f"{var}_PID=$!"
    )


def _vllm_base_flags(service: VllmServiceConfig) -> str:
    cmd = (
        f"vllm serve {shlex.quote(service.model)}"
        f" --port {service.port}"
        f" --tensor-parallel-size {service.tensor_parallel_size}"
    )
    if service.served_model_name:
        cmd += f" --served-model-name {shlex.quote(service.served_model_name)}"
    if service.pipeline_parallel_size > 1:
        cmd += f" --pipeline-parallel-size {service.pipeline_parallel_size}"
    if service.extra_args:
        cmd += " " + service.extra_args
    return cmd


def _kv_transfer_flag(service: VllmServiceConfig) -> str:
    """The --kv-transfer-config for one tier of a prefill/decode pair.

    Single-quoted because it is JSON: the value travels through the same
    single-quoted `bash -c` block as everything else, and the escaping helper
    handles it there.
    """
    if not isinstance(service, VllmPDTierConfig) or not service.kv_transfer_config:
        return ""
    config = json.dumps(service.kv_transfer_config, separators=(",", ":"))
    return f" --kv-transfer-config {shlex.quote(config)}"


def _build_vllm_command(service: VllmServiceConfig) -> str:
    cmd = _vllm_base_flags(service)
    if service.number_of_instances > 1:
        cmd += f" --data-parallel-size {service.number_of_instances}"
    if service.trust_remote_code:
        cmd += " --trust-remote-code"
    return cmd + _kv_transfer_flag(service)


def _build_vllm_single_instance_multi_node_command(service: VllmServiceConfig, total_nodes: int) -> str:
    # A single instance's tensor/pipeline-parallel footprint spans nodes. Uses vLLM's own Ray
    # *core* executor (--distributed-executor-backend ray) - not the ray.serve library, no Serve
    # deployment/ingress/HTTP proxy is involved.
    inner_cmd = _build_vllm_command(service) + " --distributed-executor-backend ray"
    resource_flags = (
        "--num-cpus=${SLURM_CPUS_PER_TASK:-$SLURM_CPUS_ON_NODE} --num-gpus=${SLURM_GPUS_PER_TASK:-$SLURM_GPUS_ON_NODE}"
    )
    # Model-serving images (e.g. vllm/vllm-openai) don't necessarily bundle the ray CLI - vLLM only
    # needs ray as a runtime dependency when the ray executor backend is actually selected - so
    # render_vllm_ray_symmetric_run installs it on the fly if it's missing. vLLM's Ray executor
    # blocks on placement-group scheduling until every node's GPUs join, so the fallback path there
    # needs no separate cluster-ready wait.
    return render_vllm_ray_symmetric_run(inner_cmd, total_nodes, resource_flags)


# vLLM refuses `--api-server-count` in headless mode ("no API servers are started in headless
# mode") and exits before loading anything. The flag is legitimate on the head node and reaches us
# through a service's own extra_args, so it is stripped from the worker command rather than
# rejected: Gym decides which nodes run headless, so Gym keeps their command valid.
# `--otlp-traces-endpoint` likewise: request spans come from the head's API server, not the workers.
_HEADLESS_INCOMPATIBLE_FLAG = re.compile(r"\s--(?:api-server-count|otlp-traces-endpoint)(?:[= ]\S+)?")


def _strip_headless_incompatible_flags(cmd: str) -> str:
    return _HEADLESS_INCOMPATIBLE_FLAG.sub("", cmd)


def _build_vllm_multi_instance_multi_node_command(
    service: VllmServiceConfig, total_nodes: int, head: str = '"$HEAD_NODE_IP"'
) -> str:
    # Data-parallel replicas span nodes. vLLM's Ray-based DP auto-placement doesn't spread ranks
    # across physical nodes - launching a single `vllm serve --data-parallel-size N` from one node
    # only sees that node's own GPUs when placing DP ranks. Real multi-node DP instead needs one
    # `vllm serve` invocation per node: the head node's serves the OpenAI API and coordinates,
    # worker nodes run `--headless` with a --data-parallel-start-rank offset. This is vLLM's
    # documented multi-node data-parallel deployment pattern and doesn't use Ray at all - each
    # node's tensor-parallel ranks stay local via vLLM's default (mp) executor backend.
    # number_of_instances is guaranteed evenly divisible by total_nodes here - api.py's
    # SubmitConfig validation enforces this before build_sbatch_script is ever called.
    dp_size_local = service.number_of_instances // total_nodes
    common = _vllm_base_flags(service) + _kv_transfer_flag(service)
    dp_flags = (
        f" --data-parallel-size {service.number_of_instances}"
        f" --data-parallel-size-local {dp_size_local}"
        f" --data-parallel-address {head}"
        f" --data-parallel-rpc-port {service.data_parallel_rpc_port}"
    )
    trust_flag = " --trust-remote-code" if service.trust_remote_code else ""
    head_cmd = common + dp_flags + trust_flag
    worker_cmd = (
        _strip_headless_incompatible_flags(common)
        + dp_flags
        + trust_flag
        + " --headless"
        + f" --data-parallel-start-rank $(( SLURM_NODEID * {dp_size_local} ))"
    )
    # Both branches go inside a single-quoted `bash -lc '...'`, and this service's
    # command carries JSON flags that are themselves single-quoted
    # (--hf-overrides, --limit-mm-per-prompt, --media-io-kwargs). Unescaped they
    # end the block early and the whole invocation word-splits; mmlu-prox died
    # that way with "/usr/bin/env: Argument list too long".
    return (
        "bash -lc '\n"
        '    if [ "$SLURM_NODEID" = "0" ]; then\n'
        f"        {escape_for_single_quoted_block(head_cmd)}\n"
        "    else\n"
        f"        {escape_for_single_quoted_block(worker_cmd)}\n"
        "    fi\n"
        "'"
    )


def _build_vllm_ray_command(service: VllmServiceConfig, total_nodes: int, head: str | None = None) -> str:
    if service.number_of_instances > 1:
        if head is None:
            return _build_vllm_multi_instance_multi_node_command(service, total_nodes)
        return _build_vllm_multi_instance_multi_node_command(service, total_nodes, head)
    return _build_vllm_single_instance_multi_node_command(service, total_nodes)


def _escape_for_double_quoted_bash(text: str) -> str:
    """Escape text for safe embedding inside a double-quoted bash string ("...")."""
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")


_RAY_SERVE_GATEWAY_SOURCE_PATH = Path(__file__).resolve().parents[2] / "ray_serve_gateway.py"


def _build_vllm_ray_serve_command(
    service: VllmServiceConfig, total_nodes: int, gpus_per_node_values: list[int]
) -> str:
    # Launches ray_serve_gateway.py, which creates the instances and routes requests via ray.serve.
    gateway_args = (
        f"--model {shlex.quote(service.model)}"
        f" --port {service.port}"
        f" --tensor-parallel-size {service.tensor_parallel_size}"
        f" --pipeline-parallel-size {service.pipeline_parallel_size}"
        f" --number-of-instances {service.number_of_instances}"
    )
    if gpus_per_node_values:
        gateway_args += f" --gpus-per-node {max(gpus_per_node_values)}"
    if service.trust_remote_code:
        gateway_args += " --trust-remote-code"
    if service.served_model_name:
        gateway_args += f" --served-model-name {shlex.quote(service.served_model_name)}"
    if service.extra_args:
        gateway_args += f" --extra-args {shlex.quote(service.extra_args)}"

    # Embeds the gateway's source directly rather than git-cloning/installing nemo_gym into the
    # vLLM container - no driver.gym_install needed for this path.
    write_gateway = render_write_file_from_base64(_RAY_SERVE_GATEWAY_SOURCE_PATH.read_text(), "ray_serve_gateway.py")
    fetch_and_run = (
        f"{write_gateway}"
        " && pip install --quiet aiohttp"
        f" && ({ENSURE_RAY_INSTALLED})"
        f" && python3 ray_serve_gateway.py {gateway_args}"
    )
    if total_nodes <= 1:
        # No multi-node Ray cluster to join - the gateway starts its own local Ray instance.
        return f'bash -lc "{_escape_for_double_quoted_bash(fetch_and_run)}"'
    resource_flags = (
        "--num-cpus=${SLURM_CPUS_PER_TASK:-$SLURM_CPUS_ON_NODE} --num-gpus=${SLURM_GPUS_PER_TASK:-$SLURM_GPUS_ON_NODE}"
    )
    # Double-quote escaping keeps the whole &&-chain as one opaque token for ray symmetric-run's
    # entrypoint, immune to the outer bash -lc live-parsing its own && operators.
    return render_vllm_ray_symmetric_run(
        f'bash -c "{_escape_for_double_quoted_bash(fetch_and_run)}"', total_nodes, resource_flags
    )


# Resolves the allocation's node list so a router can address each tier's head by
# the pool offset the tier is pinned to. `scontrol show hostnames` expands the
# compact nodelist into one hostname per line, in allocation order -- the same
# order --relative counts in.
NODE_LIST_PRELUDE = 'gym_nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))'


def _pool_head(offset: int) -> str:
    """Shell expansion for the first hostname of the pool starting at `offset`."""
    return f"${{gym_nodes[{offset}]}}"


def _nixl_pre_command(service: VllmServiceConfig) -> str:
    """Exports NIXL needs before a tier's `vllm serve` starts.

    The side-channel host is the node's own hostname and can only be known on the
    node, so it is a shell statement rather than an `env` entry.
    """
    if not isinstance(service, VllmPDTierConfig):
        return ""
    return (
        "export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)\n"
        f"export VLLM_NIXL_SIDE_CHANNEL_PORT={service.nixl_side_channel_port}"
    )


def _build_router_command(router: VllmPDServiceConfig, offsets: dict[str, tuple[int, int]]) -> str:
    """The vllm-router invocation fronting a prefill/decode pair.

    Both tiers are addressed at their pool's head node, which is where each tier's
    API rank runs (the remaining ranks in a tier are headless).
    """
    endpoints = ""
    for flag, tier in (("--prefill", router.prefill), ("--decode", router.decode)):
        start, count = offsets[tier.node_pool]
        # A per-node tier is one server per node; otherwise the tier's API rank is its head.
        for i in range(count if router.server_per_node else 1):
            endpoints += f' {flag} "http://{_pool_head(start + i)}:{tier.port}"'
    return (
        "vllm-router"
        f" --prefill-policy {shlex.quote(router.prefill_policy)}"
        f" --decode-policy {shlex.quote(router.decode_policy)}"
        " --vllm-pd-disaggregation"
        f"{endpoints}"
        # All interfaces: the driver and the health probe reach it over localhost.
        " --host 0.0.0.0"
        f" --port {router.port}"
        f" --intra-node-data-parallel-size {router.intra_node_data_parallel_size}"
        f" --request-timeout-secs {router.request_timeout_secs}"
        f" --log-level {shlex.quote(router.log_level)}"
    )


# Flags `ray start` refuses on a worker. They reach a worker through the service's
# shared extra_args; Gym decides which nodes are workers, so Gym drops them there.
_RAY_HEAD_ONLY_FLAG = re.compile(r"\s--(?:port|redis-shard-ports|include-dashboard)(?:[= ]\S+)?")


def _build_ray_command(
    service: RayServiceConfig, *, pool: str | None = None, address_var: str | None = None, worker: bool = False
) -> str:
    """`ray start` for one node of a ray service: the head, or with `worker` a node joining it.

    `address_var` names the env var holding the head's host:port (see ray_head_address_var).
    """
    # --block keeps the srun step alive. `ray start` daemonises and returns, so
    # without it the step exits the moment the node is up and Slurm tears the
    # service down again.
    cmd = "ray start --block"
    if worker:
        cmd += f' --address "${address_var}"'
    else:
        cmd += f" --head --port {service.port}"
        if address_var is not None:
            # Bind the head to the address the workers and the driver dial.
            cmd += f' --node-ip-address "${{{address_var}%:*}}"'
    if service.num_cpus is not None:
        cmd += f" --num-cpus {service.num_cpus}"
    if service.num_gpus is not None:
        cmd += f" --num-gpus {service.num_gpus}"
    resources = service.resources.get(pool, {}) if pool is not None else {}
    if resources:
        # Ray takes fractional custom resources, so the field is float-typed, but a
        # whole number is written as one: {"extra_gpu": 4}, not 4.0.
        resources = {k: int(v) if v.is_integer() else v for k, v in resources.items()}
        cmd += " --resources=" + shlex.quote(json.dumps(resources, sort_keys=True))
    extra_args = _RAY_HEAD_ONLY_FLAG.sub("", " " + service.extra_args).strip() if worker else service.extra_args
    if extra_args:
        cmd += " " + extra_args
    return cmd


_NODE_ARRAY = NODE_LIST_PRELUDE


def pool_nodes_var(pool: str) -> str:
    """The env var build_sbatch_script exports with a node pool's comma-separated hosts."""
    return f"GYM_POOL_{bash_var(pool)}_NODES"


def _places_services(config: SubmitConfig, is_multi_node: bool) -> bool:
    """Whether the script declares the allocation's host array to place services with."""
    return is_multi_node or any(s.node_pool for s in config.deployed_services.values())


def _pool_node_exports(config: SubmitConfig, compute: SlurmComputeConfig, is_multi_node: bool) -> dict[str, str]:
    """Each node pool variable the batch script exports, with the shell expression of its hosts."""
    if not _places_services(config, is_multi_node):
        return {}
    exports = {}
    offsets = _pool_offsets(compute)
    for name, (start, count) in offsets.items():
        if count:
            exports[pool_nodes_var(name)] = f'"$(IFS=,; echo "${{gym_nodes[*]:{start}:{count}}}")"'
    for service in config.deployed_services.values():
        if isinstance(service, VllmNodeServiceConfig) and service.server_per_node:
            start, count = offsets[service.node_pool]
            exports.update({service.node_host_var(i): f'"${{gym_nodes[{start + i}]}}"' for i in range(count)})
    return exports


def exported_pool_node_vars(config: SubmitConfig, compute: SlurmComputeConfig) -> set[str]:
    """The node pool variables (``GYM_POOL_*``) that build_sbatch_script exports for ``config`` on ``compute``."""
    return set(_pool_node_exports(config, compute, _node_totals(compute)[0] > 1))


def _render_pool_nodes(config: SubmitConfig, compute: SlurmComputeConfig, is_multi_node: bool) -> str:
    """Declare the allocation's hosts, and export each node pool's, for --nodelist."""
    if not _places_services(config, is_multi_node):
        return ""
    exports = _pool_node_exports(config, compute, is_multi_node)
    return "\n".join([_NODE_ARRAY, *(f"export {name}={value}" for name, value in exports.items())])


def ray_head_address_var(ray_service: str) -> str:
    """The env var build_sbatch_script exports with a ray service's head host:port."""
    return f"GYM_RAY_ADDRESS_{bash_var(ray_service)}"


def ray_workers_var(ray_service: str, pool: str) -> str:
    """The env var build_sbatch_script exports with a ray service's worker hosts in one pool."""
    return f"GYM_RAY_{bash_var(ray_service)}_{bash_var(pool)}_WORKERS"


def _ray_worker_ranges(
    service: RayServiceConfig, compute: SlurmComputeConfig, head_node: int
) -> dict[str, tuple[int, int]]:
    """Each spanned pool's worker nodes as (first index, count): every node but the head.

    The head is the driver's node, which is always the first node of some pool.
    """
    offsets = _pool_offsets(compute)
    ranges: dict[str, tuple[int, int]] = {}
    for pool in service.node_pools:
        start, count = offsets[pool]
        if start == head_node:
            start, count = start + 1, count - 1
        if count > 0:
            ranges[pool] = (start, count)
    return ranges


def _render_ray_head_addresses(config: SubmitConfig, compute: SlurmComputeConfig) -> str:
    """Export every ray service's head address, and its worker hosts, from the nodes Slurm gave it.

    The head runs beside the driver. Workers and the driver join it without knowing,
    when the config is written, which host the job will land on.
    """
    services = {n: s for n, s in config.deployed_services.items() if isinstance(s, RayServiceConfig)}
    if not services:
        return ""
    head_node = _driver_node(config, compute)
    lines = [] if _places_services(config, _node_totals(compute)[0] > 1) else [_NODE_ARRAY]
    for name, service in services.items():
        ip = f"$(getent hosts ${{gym_nodes[{head_node}]}} | awk '{{print $1}}')"
        lines.append(f'export {ray_head_address_var(name)}="{ip}:{service.port}"')
        for pool, (start, count) in _ray_worker_ranges(service, compute, head_node).items():
            lines.append(f'export {ray_workers_var(name, pool)}="$(IFS=,; echo "${{gym_nodes[*]:{start}:{count}}}")"')
    return "\n".join(lines)


def _pool_of(compute: SlurmComputeConfig, node: int) -> str | None:
    for name, (start, count) in _pool_offsets(compute).items():
        if start <= node < start + count:
            return name
    return None


def _ray_steps(name: str, service: RayServiceConfig, config: SubmitConfig, compute: SlurmComputeConfig) -> list[str]:
    """The srun step names of a ray service, as _render_ray_service names them."""
    head_node = _driver_node(config, compute)
    return [name] + [f"{name}_{pool}_workers" for pool in _ray_worker_ranges(service, compute, head_node)]


def _render_ray_service(
    name: str,
    service: RayServiceConfig,
    config: SubmitConfig,
    compute: SlurmComputeConfig,
    driver_node: int | None,
) -> str:
    """A ray service's srun steps: the head beside the driver, then one step per spanned pool's workers.

    Every step uses the service's one container, env and mounts.
    """
    total_nodes, total_ntasks = _node_totals(compute)
    head_node = _driver_node(config, compute)
    head_pool = _pool_of(compute, head_node)
    address_var = ray_head_address_var(name)
    steps = [
        _render_service_command(
            name,
            service.container,
            _build_ray_command(
                service, pool=head_pool if head_pool in service.node_pools else None, address_var=address_var
            ),
            service.env or None,
            service.mounts or None,
            nodes=_srun_nodes(service, compute, total_nodes),
            ntasks=_srun_ntasks(service, compute, total_nodes, total_ntasks),
            pre_command=service.pre_command,
            nodelist=_service_nodelist(service, driver_node, total_nodes),
            account=compute.account,
        )
    ]
    # A worker only joins a running head, and the head may still be installing.
    wait_for_head = f'until ray status --address "${address_var}" >/dev/null 2>&1; do sleep 5; done'
    for pool, (_, count) in _ray_worker_ranges(service, compute, head_node).items():
        steps.append(
            _render_service_command(
                f"{name}_{pool}_workers",
                service.container,
                _build_ray_command(service, pool=pool, address_var=address_var, worker=True),
                service.env or None,
                service.mounts or None,
                nodes=count,
                ntasks=count,
                pre_command=f"{service.pre_command.rstrip()}\n{wait_for_head}".lstrip(),
                nodelist=ray_workers_var(name, pool),
                account=compute.account,
            )
        )
    return "\n\n".join(steps)


_BUILDERS = {
    VllmServiceConfig: _build_vllm_command,
    VllmNodeServiceConfig: _build_vllm_command,
    VllmPDTierConfig: _build_vllm_command,
    RayServiceConfig: _build_ray_command,
}


def _vllm_spans_multiple_nodes(service: ServiceConfig, total_nodes: int) -> bool:
    # Node count alone determines this: multi-node compute always spans a vLLM service across
    # nodes via Ray, regardless of number_of_instances (single instance's TP/PP, or DP replicas).
    # Non-vLLM services (e.g. a plain Ray head) never span nodes this way.
    return isinstance(service, VllmServiceConfig) and total_nodes > 1


def _build_service_command(
    service: ServiceConfig,
    total_nodes: int,
    gpus_per_node_values: list[int],
    offsets: dict[str, tuple[int, int]] | None = None,
) -> str:
    if isinstance(service, VllmPDServiceConfig):
        assert offsets is not None
        return _build_router_command(service, offsets)
    if isinstance(service, VllmServiceConfig) and effective_ray_serve(service, total_nodes, gpus_per_node_values):
        return _build_vllm_ray_serve_command(service, total_nodes, gpus_per_node_values)
    if _vllm_spans_multiple_nodes(service, total_nodes):
        # A pinned service's data-parallel ranks coordinate on its own pool's head.
        # Pointing them at the allocation's head node instead would make two tiers
        # of a prefill/decode pair try to coordinate through the same rank 0.
        head = None
        if service.node_pool is not None and offsets is not None:
            head = _pool_head(offsets[service.node_pool][0])
        return _build_vllm_ray_command(service, total_nodes, head)
    return _BUILDERS[type(service)](service)


def _vllm_api_node(
    service: VllmServiceConfig, compute: SlurmComputeConfig, driver_node: int | None, total_nodes: int
) -> int | None:
    """The allocation node whose vLLM API server a `localhost` endpoint would reach, or None when the
    service runs an API on more than one node (one server per pool node, Ray Serve replicas across nodes).

    Mirrors the placement the command builders and `_service_nodelist` produce: a pinned service
    answers on its pool's first node, an unpinned multi-node service on node 0, and an unpinned
    single-node service beside the driver.
    """
    nodes = _service_nodes(service, compute, total_nodes)
    if isinstance(service, VllmPDTierConfig) and service.server_per_node and nodes > 1:
        return None
    gpus_per_node_values = [p.gpus_per_node for p in compute.node_pools.values() if p.gpus_per_node is not None]
    if nodes > 1 and effective_ray_serve(service, nodes, gpus_per_node_values):
        return None
    if service.node_pool is not None:
        return _pool_offsets(compute)[service.node_pool][0]
    if _vllm_spans_multiple_nodes(service, total_nodes):
        return 0
    return driver_node if driver_node is not None else 0


def _with_vllm_traces(
    name: str, service: ServiceConfig, config: SubmitConfig, compute: SlurmComputeConfig, driver_node: int | None
) -> ServiceConfig:
    """The service with vLLM request tracing switched on, when `otel.vllm_traces` asks for it.

    The flag and env go through the service's own `extra_args` and `env`, so every command builder
    (plain, multi-node Ray, data-parallel head, Ray Serve replicas, prefill/decode tiers) carries
    them without knowing about tracing. A service's explicit env wins over the defaults here.

    vLLM exports to `localhost`, so only a service whose single API server runs on the collector's
    node is traced. A service answering on another node, or on several nodes, is left alone rather
    than pointed at a collector it cannot reach.
    """
    if not (otel_active(config) and config.otel.vllm_traces and isinstance(service, VllmServiceConfig)):
        return service
    total_nodes, _ = _node_totals(compute)
    collector_node = driver_node if driver_node is not None else 0
    if _vllm_api_node(service, compute, driver_node, total_nodes) != collector_node:
        return service
    extra_args = f"{service.extra_args} {vllm_traces_flag()}".strip()
    env = {**vllm_traces_env(config.otel.component, name), **service.env}
    return service.model_copy(update={"extra_args": extra_args, "env": env})


# Only a job.sh whose collector step copies its node-local jsonl into the job directory has this text.
COLLECTOR_LOCAL_DIR_MARKER = f"export {COLLECTOR_LOCAL_DIR_ENV}="


def _collector_command(config: SubmitConfig, remote_bench_dir: Path) -> str:
    """Run a node-local copy of the collector binary, then append its node-local jsonl into `<job dir>/otel/`.

    The copy-out runs in the collector's own step, the one place that sees its node-local directory: the
    collector may run on another node than the batch script, or in a container.
    """
    binary = shlex.quote(config.otel.binary)
    name = shlex.quote(Path(config.otel.binary).name)
    otel_dir = shlex.quote(str(remote_bench_dir / COLLECTOR_DIR))
    script = "; ".join(
        [
            f'src=$(command -v {binary}) || {{ echo "OTel collector binary not found: "{binary} >&2; exit 127; }}',
            f'dir=$(mktemp -d "{COLLECTOR_LOCAL_DIR_PREFIX}$SLURM_JOB_ID.XXXXXX") && cp "$src" "$dir"/{name} || exit 1',
            f'{COLLECTOR_LOCAL_DIR_MARKER}"$dir"',
            # Slurm's TERM at the time limit reaches this shell too: pass it on and wait for the flush.
            'trap "kill -TERM \\$pid 2>/dev/null" TERM INT',
            f'"$dir"/{name} --config {shlex.quote(str(collector_config_path(remote_bench_dir)))} & pid=$!',
            "wait $pid; rc=$?",
            "while kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done",
            # Appended, so the files keep every segment of a resumed run; ignoring TERM keeps the copy whole.
            'trap "" TERM INT',
            f'for s in {" ".join(COLLECTOR_FILE_SIGNALS)}; do if [ -e "$dir/$s.jsonl" ]; then '
            f'cat "$dir/$s.jsonl" >> {otel_dir}/"$s.jsonl" && rm -f "$dir/$s.jsonl"; fi; done',
            f'rm -f "$dir"/{name}; rmdir "$dir" 2>/dev/null',
            "exit $rc",
        ]
    )
    return f"sh -c {shlex.quote(script)}"


# The per-job collector ports: three consecutive ports from a slot that starts at the job id, on the collector's node.
# A slot is skipped when a socket on the node already uses one of its ports on any address (without /proc, only a
# listener on 127.0.0.1 is seen), when one of the job's own services will listen on one, or when an earlier start of
# this job's collector could not bind them ($1).
_COLLECTOR_PORT_PROBE = """\
slots=$(( ({high} - {low} + 1) / 3 ))
used=
if [ -r /proc/net/tcp ]; then
    while read -r _ address _; do used="$used $((16#${{address##*:}}))"; done \\
        < <(tail -q -n +2 /proc/net/tcp /proc/net/tcp6 2>/dev/null)
fi
for attempt in $(seq 0 {attempts}); do
    base=$(( {low} + 3 * ((SLURM_JOB_ID + attempt) % slots) ))
    free=1
    for port in $base $((base + 1)) $((base + 2)); do
        case " {reserved} $1 $used " in *" $port "*) free=0; break ;; esac
        if [ ! -r /proc/net/tcp ] && (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then free=0; break; fi
    done
    if [ $free -eq 1 ]; then echo $base; exit 0; fi
done
exit 1"""
_COLLECTOR_PORT_ATTEMPTS = 50

_COLLECTOR_START = """\
# Telemetry collector for this job, on ports of its own: another job on the node may hold the ports a fixed choice
# would take. A collector config from a launcher that predates the per-job ports listens on the fixed ones.
gym_otel_pick_ports() {{
    if grep -qF -- {marker} {collector_config}; then
        GYM_OTEL_PORT_BASE=$({probe} gym-otel-ports "$GYM_OTEL_TRIED") || GYM_OTEL_PORT_BASE=
        GYM_OTEL_OWNER="{owner}"
    else
        GYM_OTEL_PORT_BASE={fixed} GYM_OTEL_OWNER=
    fi
    if [ -z "$GYM_OTEL_PORT_BASE" ]; then
        echo "ERROR: no free telemetry collector ports in {low}-{high} on the collector's node." >&2
        exit 1
    fi
    export {grpc}=$GYM_OTEL_PORT_BASE {http}=$((GYM_OTEL_PORT_BASE + 1)) {health}=$((GYM_OTEL_PORT_BASE + 2))
    export OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:${http}"
    echo "Telemetry collector ports: OTLP gRPC ${grpc}, OTLP HTTP ${http}, health ${health}"
}}
# It counts as started once its health check answers with this job's id, so another job's collector on the same ports
# never passes for it. A start that cannot bind its ports is repeated on others, before any step that sends to them.
GYM_OTEL_TRIED=
for _start in $(seq 1 {starts}); do
    gym_otel_pick_ports
{service}
    echo "Waiting for {name} at {url}..."
    GYM_OTEL_STATE=timeout
    for _i in $(seq 1 {polls}); do
        # Its own step first: another job's collector may answer on these ports while this one could not bind them.
        if ! kill -0 ${pid} 2>/dev/null; then
            GYM_OTEL_STATE=exited
            break
        fi
        if GYM_OTEL_BODY=$(curl -sf "{url}/" 2>/dev/null) \\
            && {{ [ -z "$GYM_OTEL_OWNER" ] || [ "$GYM_OTEL_BODY" = "$GYM_OTEL_OWNER" ]; }}; then
            GYM_OTEL_STATE=ready
            break
        fi
        sleep 1
    done
    if [ $GYM_OTEL_STATE != exited ] || [ -z "$GYM_OTEL_OWNER" ]; then break; fi
    echo "  {name} exited on ports $GYM_OTEL_PORT_BASE-$((GYM_OTEL_PORT_BASE + 2)). The end of its log:"
    tail -n 3 {log} 2>/dev/null | sed 's/^/    /'
    GYM_OTEL_TRIED="$GYM_OTEL_TRIED $GYM_OTEL_PORT_BASE"
done
case $GYM_OTEL_STATE in
ready) echo "  {name} ready." ;;
exited) echo "  {name} died during startup."; exit 1 ;;
*) echo "ERROR: {name} did not become healthy after {polls} seconds."; exit 1 ;;
esac"""
_COLLECTOR_STARTS = 5


def _raw_flag_ports(text: str) -> set[int]:
    """Ports that raw flags set, read as the shell passes them on: `--dashboard-port=8266`, `--dashboard-port '8266'`."""
    try:
        words = shlex.split(text)
    except ValueError:  # Not one shell command line, such as an unbalanced quote: drop the quotes instead.
        words = re.sub(r"[\"']", "", text).split()
    ports = set()
    for word, following in zip(words, [*words[1:], ""]):
        flag, assigned, value = word.partition("=")
        if flag == "--port" or (flag.startswith("--") and flag.endswith(("-port", "_port"))):
            value = value if assigned else following
            if value.isascii() and value.isdigit():
                ports.add(int(value))
    return ports


def _collector_reserved_ports(config: SubmitConfig) -> list[int]:
    """Ports the job's own services and scrape targets will listen on, so the collector does not take one first.

    A service names a port in a typed field (`port`, `*_port`) or in a raw flag among its arguments.
    """
    obs = config.otel
    ports = {obs.gpu_metrics_port, obs.node_metrics_port, 6379, 8265}  # Ray's GCS and dashboard

    def collect(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if (key == "port" or key.endswith("_port")) and isinstance(item, int) and not isinstance(item, bool):
                    ports.add(item)
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, str):
            ports.update(_raw_flag_ports(value))

    for service in config.deployed_services.values():
        collect(service.model_dump())
    return sorted(port for port in ports if port is not None)


def _collector_port_probe(config: SubmitConfig) -> str:
    """The bash script that prints the first port of a free slot for the job's collector (see _COLLECTOR_PORT_PROBE)."""
    low, high = COLLECTOR_PORT_RANGE
    return _COLLECTOR_PORT_PROBE.format(
        low=low,
        high=high,
        attempts=_COLLECTOR_PORT_ATTEMPTS - 1,
        reserved=" ".join(str(port) for port in _collector_reserved_ports(config)),
    )


def _render_collector_service(
    config: SubmitConfig,
    remote_bench_dir: Path,
    *,
    is_multi_node: bool,
    driver_node: int | None = None,
    account: str | None = None,
) -> str:
    """The collector's srun step, on ports picked for this job and waited for before the model services start, so
    every step that sends telemetry gets the ports this job's collector holds and the scrape covers their startup.

    Runs on exactly one node, the batch host. That is the first node of the allocation, which is
    also where the Ray prelude puts the head of a multi-node vLLM service and where the driver runs,
    so `localhost:<port>` reaches the API server and the OTLP endpoints from the same node. In a
    container the job directory is mounted for the config and the copied `otel/*.jsonl`; on the
    node it is simply there, so no mounts or workdir are passed.
    """
    obs = config.otel
    probe = f"bash -c {shlex.quote(_collector_port_probe(config))}"
    if driver_node:
        account_flag = f" --account={shlex.quote(account)}" if account else ""
        probe = f'srun --overlap --nodelist="${{gym_nodes[{driver_node}]}}" --nodes=1 --ntasks=1{account_flag} {probe}'
    command = _collector_command(config, remote_bench_dir)
    container_kwargs = (
        {"mounts": [f"{remote_bench_dir}:{remote_bench_dir}"], "workdir": str(remote_bench_dir)}
        if obs.container is not None
        else {}
    )
    service = _render_service_command(
        COLLECTOR_SERVICE_NAME,
        obs.container,
        command,
        env={
            **({obs.token_env: f"{RUNTIME_ENV_PREFIX}{obs.token_env}"} if obs.remote_export else {}),
            "SLURM_JOB_ID": f"{RUNTIME_ENV_PREFIX}SLURM_JOB_ID",
        },
        single_node=is_multi_node,
        # Beside the driver: it scrapes the policy API on localhost, as the driver calls it.
        nodelist=f"gym_nodes[{driver_node}]" if driver_node is not None else None,
        nodes=1 if driver_node is not None else None,
        ntasks=1 if driver_node is not None else None,
        # Not watched: losing the collector costs telemetry, not the run, so its step keeps Slurm's defaults.
        end_step_on_task_exit=False,
        account=account,
        **container_kwargs,
    )
    low, high = COLLECTOR_PORT_RANGE
    return _COLLECTOR_START.format(
        marker=shlex.quote(f"${{env:{COLLECTOR_HEALTH_PORT_ENV}}}"),
        collector_config=shlex.quote(str(collector_config_path(remote_bench_dir))),
        probe=probe,
        owner=COLLECTOR_HEALTHY_BODY.format(job_id=_RUNTIME_JOB_ID),
        fixed=FIXED_COLLECTOR_PORTS[0],
        low=low,
        high=high,
        grpc=COLLECTOR_GRPC_PORT_ENV,
        http=COLLECTOR_HTTP_PORT_ENV,
        health=COLLECTOR_HEALTH_PORT_ENV,
        starts=_COLLECTOR_STARTS,
        service="\n".join(f"    {line}" for line in service.splitlines()),
        name=COLLECTOR_SERVICE_NAME,
        # The collector runs beside the driver, which the batch host reaches as _probe_host says.
        url=f"http://{_probe_host(driver_node or 0)}:${{{COLLECTOR_HEALTH_PORT_ENV}}}",
        pid=f"{bash_var(COLLECTOR_SERVICE_NAME)}_PID",
        polls=obs.health_check_timeout_seconds,
        log=log_path(COLLECTOR_SERVICE_NAME, _RUNTIME_JOB_ID),
    )


def _render_collector_shutdown(
    config: SubmitConfig,
    remote_bench_dir: Path,
    driver_node: int | None = None,
    *,
    before_exit: str = "",
    flush_on_request: bool = False,
) -> str:
    """Run after the driver: stop the collector, keeping the driver's exit code. `before_exit` runs last, just
    before the exit. With `flush_on_request`, a driver that asked for the stop before its exports already has it
    (see `_render_collector_flush_on_request`), and it is not repeated.
    """
    stop = _render_collector_stop(config, remote_bench_dir, driver_node)
    if flush_on_request:
        stop = (
            f'if [ -e "${{{TELEMETRY_FLUSH_ENV}}}.requested" ]; then\n'
            '    wait "$_gym_flush_pid" || true\n'
            "else\n"
            '    kill "$_gym_flush_pid" 2>/dev/null || true\n'
            "    _gym_stop_collector\n"
            "fi\n"
        )
    return f"DRIVER_RC=$?\n{stop}{before_exit}exit $DRIVER_RC"


# How often the job script looks for the driver's request to stop the collector. It looks for the whole evaluation, on a
# shared filesystem, so not more often than the other loops of the script.
_FLUSH_REQUEST_POLL_SECONDS = 5


def _render_collector_flush_on_request(
    config: SubmitConfig, remote_bench_dir: Path, driver_node: int | None = None
) -> str:
    """Run before the driver: stop the collector as soon as the driver asks for it.

    The collector's files reach the benchmark's directory only when it stops, and an export that uploads the
    directory runs inside the driver step. The driver may be in a container without a view of the collector, so the
    two talk through files in the benchmark's directory, one pair per Slurm job.
    """
    base = f"${{{TELEMETRY_FLUSH_ENV}}}"
    path = shlex.quote(str(remote_bench_dir / TELEMETRY_FLUSH_FILENAME))
    return (
        f'{TELEMETRY_FLUSH_ENV}={path}".${{SLURM_JOB_ID}}"\n'
        f'rm -f "{base}.requested" "{base}.done"\n'
        f"_gym_stop_collector() {{\n{_render_collector_stop(config, remote_bench_dir, driver_node, mark_cut=True)}}}\n"
        "(\n"
        f'    until [ -e "{base}.requested" ]; do sleep {_FLUSH_REQUEST_POLL_SECONDS}; done\n'
        "    _gym_stop_collector\n"
        # Not empty when the collector was cut off, which may have left its files incomplete. Moved into place, so the
        # driver never reads it half written.
        f'    printf %s "${{_gym_collector_cut:-}}" > "{base}.stopped" && mv "{base}.stopped" "{base}.done"\n'
        ") &\n"
        "_gym_flush_pid=$!\n"
    )


def _render_collector_stop(
    config: SubmitConfig, remote_bench_dir: Path, driver_node: int | None, *, mark_cut: bool = False
) -> str:
    """One more scrape interval so the final counters are seen, then a graceful stop.

    With `mark_cut`, `_gym_collector_cut` is set when the collector did not finish in time and its step is ended.

    The TERM goes to the collector process itself, matched by its unique `--config` path. Sent to
    `srun` instead, TERM makes Slurm kill the step outright and INT is treated as a console
    interrupt; neither reaches the collector, so its final batch and the copy of its jsonl would be lost.
    """
    pid = f"${bash_var(COLLECTOR_SERVICE_NAME)}_PID"
    # Anchored to the node-local copy of the binary: the srun and the shell that launched it carry the same
    # `--config <path>` on their own command lines, and a TERM to srun makes Slurm kill the step outright.
    name = re.escape(Path(config.otel.binary).name)
    config_path = re.escape(str(collector_config_path(remote_bench_dir)))
    pattern = (
        shlex.quote(f"^{re.escape(COLLECTOR_LOCAL_DIR_PREFIX)}")
        + '"$SLURM_JOB_ID"'
        + shlex.quote(f"\\.[^/]+/{name} --config {config_path}")
    )
    signal = f'pkill -TERM -u "$USER" -f -- {pattern}'
    if driver_node:
        # pkill sees only its own node, and the collector runs beside the driver, here not on the batch host.
        signal = f'srun --overlap --nodelist="${{gym_nodes[{driver_node}]}}" --nodes=1 --ntasks=1 {signal}'
    return (
        f"sleep {FINAL_SCRAPE_GRACE_SECONDS}\n"
        f"{signal} || true\n"
        f"for _i in $(seq 1 {SHUTDOWN_WAIT_SECONDS}); do kill -0 {pid} 2>/dev/null || break; sleep 1; done\n"
        + (f"kill -0 {pid} 2>/dev/null && _gym_collector_cut=1\n" if mark_cut else "")
        + f"kill -TERM {pid} 2>/dev/null || true\n"
    )


_WATCHED_DRIVER_TEMPLATE = """\
{driver} &
_gym_driver_pid=$!
_gym_service_exited() {{
    # A successful run tears its services down as the driver ends: if the driver is already gone, its status stands.
    # Once the evaluation has succeeded (a driver with exports writes the marker then), a service that is lost
    # costs nothing the exports need, so the driver is left to finish and its status stands.
    if [ -e "${{GYM_EVAL_SUCCEEDED_MARKER:-}}" ] || ! kill -0 "$_gym_driver_pid" 2>/dev/null; then
        wait "$_gym_driver_pid"
        return
    fi
    wait "$2"
    local status=$?
    echo "ERROR: service $1 exited (status $status) while the driver was running; stopping the driver."
    kill -TERM "$_gym_driver_pid" 2>/dev/null
    wait "$_gym_driver_pid"
    return 1
}}
_gym_run_driver() {{
    while kill -0 "$_gym_driver_pid" 2>/dev/null; do
{checks}
        sleep 5
    done
    wait "$_gym_driver_pid"
}}
_gym_run_driver"""


def _render_watched_driver(driver: str, services: list[str]) -> str:
    """The driver step, ended with TERM if a service it depends on exits first.

    A dead service would otherwise leave the driver retrying it until the walltime. The job exits
    non-zero instead, so the auto-resume chain reruns it with fresh services; TERM is what the
    driver gets at the time limit, so its in-flight rollouts leave no row and run again on resume.
    That applies while the evaluation runs. When the driver has exports it creates the marker named by
    `GYM_EVAL_SUCCEEDED_MARKER` as soon as the evaluation succeeds, and from then on a lost service no
    longer ends the driver: the exports do not use it, and a requeue would reload the model for nothing.
    The driver's PID is kept in a lowercase variable, which no service's uppercase <NAME>_PID can overwrite.
    """
    if not services:
        return driver
    checks = "\n".join(
        f"        kill -0 ${bash_var(name)}_PID 2>/dev/null || {{ _gym_service_exited {name} ${bash_var(name)}_PID; return; }}"
        for name in services
    )
    return _WATCHED_DRIVER_TEMPLATE.format(driver=driver, checks=checks)


def _render_lustre_md_stats_start(compute: SlurmComputeConfig, remote_bench_dir: Path, total_nodes: int) -> str:
    """Define the `lustre_md_stats` snapshot and take the `start` one, before any service starts.

    A multi-node job reads every node in one host step (no container: lctl is a host tool); one node reads in place.
    """
    stats_file = (
        shlex.quote(str(remote_bench_dir / LOGS_DIRNAME / STATS_FILE_PREFIX)) + f'"$SLURM_JOB_ID"{STATS_FILE_SUFFIX}'
    )
    step = (
        f"srun --overlap --nodes={total_nodes} --ntasks={total_nodes} --ntasks-per-node=1"
        f" --account={shlex.quote(compute.account)} "
        if total_nodes > 1
        else ""
    )
    return f"{render_lustre_md_stats_prelude(stats_file, step)}\n_gym_md_stats {START}"


def _pool_offsets(compute: SlurmComputeConfig) -> dict[str, tuple[int, int]]:
    """Each pool's (first node index, node count) within the allocation.

    Pools are laid out contiguously in declaration order, which is the order the
    single #SBATCH --nodes total is built from, so pool i owns the nodes after
    every pool before it.
    """
    offsets: dict[str, tuple[int, int]] = {}
    start = 0
    for name, pool in compute.node_pools.items():
        offsets[name] = (start, pool.nodes)
        start += pool.nodes
    return offsets


def _service_nodes(service: ServiceConfig, compute: SlurmComputeConfig, total_nodes: int) -> int:
    """How many nodes this service actually runs on.

    A service pinned to a pool sees only that pool, so a single-node pool inside a
    ten-node job is a single-node deployment and must not be built as a multi-node
    Ray one.
    """
    if service.node_pool is None:
        return total_nodes
    return compute.node_pools[service.node_pool].nodes


def _driver_node(config: SubmitConfig, compute: SlurmComputeConfig) -> int:
    """The node the driver runs on in a multi-node job: the policy's first node.

    The driver reaches the policy on localhost. A multi-node policy serves its API
    from node 0, and a pinned one from its pool's first node.
    """
    policy = config.deployed_services.get(config.driver.policy_model or "")
    if policy is not None and policy.node_pool is not None:
        return _pool_offsets(compute)[policy.node_pool][0]
    return 0


def _service_nodelist(service: ServiceConfig, driver_node: int | None, total_nodes: int) -> str | None:
    """What a service's --nodelist names, as the shell variable it expands.

    A pinned service names its pool. In a multi-node job an unpinned service that
    fits on one node joins the driver, which reaches it on localhost; otherwise
    Slurm could start it on any node.
    """
    if service.node_pool is not None:
        return pool_nodes_var(service.node_pool)
    if driver_node is not None and not _vllm_spans_multiple_nodes(service, total_nodes):
        return f"gym_nodes[{driver_node}]"
    return None


def _build_nodes(service: ServiceConfig, compute: SlurmComputeConfig, total_nodes: int) -> int:
    """Nodes the service command is written for; a per-node server is a single-node command."""
    if isinstance(service, (VllmPDTierConfig, VllmNodeServiceConfig)) and service.server_per_node:
        return 1
    return _service_nodes(service, compute, total_nodes)


def _srun_nodes(service: ServiceConfig, compute: SlurmComputeConfig, total_nodes: int) -> int | None:
    nodes = _service_nodes(service, compute, total_nodes)
    if service.node_pool is not None:
        return nodes
    if _vllm_spans_multiple_nodes(service, total_nodes):
        return total_nodes
    return 1 if total_nodes > 1 else None


def _srun_ntasks(
    service: ServiceConfig,
    compute: SlurmComputeConfig,
    total_nodes: int,
    total_ntasks: int,
) -> int | None:
    if service.node_pool is not None:
        pool = compute.node_pools[service.node_pool]
        return pool.nodes * pool.ntasks_per_node
    if _vllm_spans_multiple_nodes(service, total_nodes):
        return total_ntasks
    return 1 if total_nodes > 1 else None


def _node_totals(compute: SlurmComputeConfig) -> tuple[int, int]:
    total_nodes = sum(pool.nodes for pool in compute.node_pools.values())
    total_ntasks = sum(pool.nodes * pool.ntasks_per_node for pool in compute.node_pools.values())
    return total_nodes, total_ntasks


def _with_default_capture_dir(run: dict[str, Any], remote_bench_dir: Path) -> dict[str, Any]:
    """Enable capture for submitted evaluations unless explicitly disabled.

    Auto-derive model_call_capture_dir from this benchmark's own real output
    directory when observability is on and the caller didn't set one.

    Hydra interpolation resolves before remote_bench_dir exists (it's computed
    here, in build_sbatch_script, well after SubmitConfig validation), so
    there's no way for a YAML value to reference it -- this has to happen in
    Python, once the real path is known. An explicit model_call_capture_dir in
    run always wins over this default.
    """
    run = {OBSERVABILITY_ENABLED_KEY_NAME: True, **run}
    if run.get(OBSERVABILITY_ENABLED_KEY_NAME) and MODEL_CALL_CAPTURE_DIR_KEY_NAME not in run:
        return {**run, MODEL_CALL_CAPTURE_DIR_KEY_NAME: str(remote_bench_dir / MODEL_CALLS_DIRNAME)}
    return run


def planned_directories(config: SubmitConfig, benchmark_name: str, remote_bench_dir: Path) -> dict[str, str | None]:
    """Where the benchmark's job script writes, by the name of the job record's field; None for what it never writes."""
    benchmark = config.driver.benchmarks[benchmark_name]
    capture_dir = None
    if benchmark.command is None:
        run = _with_default_capture_dir(benchmark.run, remote_bench_dir)
        if run[OBSERVABILITY_ENABLED_KEY_NAME] and run.get(MODEL_CALL_CAPTURE_DIR_KEY_NAME):
            capture_dir = str(run[MODEL_CALL_CAPTURE_DIR_KEY_NAME])
    return {
        "artifacts_dir": str(remote_bench_dir / ARTIFACTS_DIRNAME),
        "otel_dir": str(remote_bench_dir / COLLECTOR_DIR) if otel_active(config) else None,
        "model_calls_dir": capture_dir,
        "exports_dir": str(remote_bench_dir / EXPORTS_DIRNAME) if effective_exports(config, benchmark_name) else None,
    }


# Set to 1 for the driver of a job that only has exports to finish.
EXPORTS_ONLY_ENV = "GYM_EXPORTS_ONLY"

# Set for each reverify step: the run's rollouts file, so a resources server can read what /verify is not sent
# (the saved rewards, for instance) from its config with ${oc.env:NEMO_GYM_REVERIFY_SOURCE_ROLLOUTS}.
REVERIFY_SOURCE_ROLLOUTS_ENV = "NEMO_GYM_REVERIFY_SOURCE_ROLLOUTS"


def reverify_steps(benchmark: BenchmarkRunConfig, remote_bench_dir: Path) -> list[tuple[str, str]]:
    """(step name, command) for each reverify step of a benchmark."""
    artifacts = remote_bench_dir / ARTIFACTS_DIRNAME
    rollouts = shlex.quote(str(artifacts / ROLLOUTS_FILENAME))
    inputs = shlex.quote(str(artifacts / "rollouts_materialized_inputs.jsonl"))
    steps = []
    for name, step in benchmark.reverify.items():
        command = " ".join(
            [
                f"{REVERIFY_SOURCE_ROLLOUTS_ENV}={rollouts}",
                "gym eval reverify",
                *(f"--config {shlex.quote(path)}" for path in step.config),
                f"--inputs {inputs}",
                f"--rollouts {rollouts}",
                f"--output {shlex.quote(str(artifacts / f'rollouts_{name}.jsonl'))}",
                *flatten_export_args(step.overrides),
            ]
        )
        steps.append((name, command))
    return steps


def _reverify_services(config: SubmitConfig, benchmark: BenchmarkRunConfig, remote_bench_dir: Path) -> set[str]:
    """The deployed services the reverify steps of a benchmark may call: any that can serve their judge.

    A step does not run the policy again, so the policy's own services count only when a step names the policy's port
    in its settings, to judge with the policy model.
    """
    if not benchmark.reverify:
        return set()
    policy = config.driver.policy_model
    service = config.services.get(policy or "")
    commands = [command for _, command in reverify_steps(benchmark, remote_bench_dir)]
    if service is None or any(re.search(rf"\b{service.port}\b", command) for command in commands):
        return set(config.deployed_services)
    tiers = service.tiers(policy) if isinstance(service, VllmPDServiceConfig) else {}
    return set(config.deployed_services) - {policy, *tiers}


def _command_env(benchmark: BenchmarkRunConfig, remote_bench_dir: Path) -> dict[str, str]:
    """Environment a `command` benchmark gets in place of `gym eval run` arguments.

    Values are already literal here (driver.env prefixes were resolved at
    validation time), so they are passed through as-is.
    """
    env = {"NEMO_GYM_BENCH_DIR": str(remote_bench_dir)}
    for key, name in (
        ("policy_base_url", "NEMO_GYM_POLICY_BASE_URL"),
        ("policy_model_name", "NEMO_GYM_POLICY_MODEL_NAME"),
        ("policy_api_key", "NEMO_GYM_POLICY_API_KEY"),
    ):
        value = benchmark.run.get(key)
        if value is not None:
            env[name] = str(value)
    return env


def _probe_host(node: int) -> str:
    """How the batch script, which runs on the allocation's first node, reaches `node`."""
    return "localhost" if node == 0 else _pool_head(node)


def _health_check_host(
    service: ServiceConfig,
    config: SubmitConfig,
    compute: SlurmComputeConfig,
    driver_node: int | None,
    total_nodes: int,
) -> str:
    """Where this service answers its health probe: the node it runs on, as _service_nodelist places it."""
    if isinstance(service, RayServiceConfig):
        return _probe_host(_driver_node(config, compute))
    if service.node_pool is not None:
        return _probe_host(_pool_offsets(compute)[service.node_pool][0])
    if driver_node is not None and not _vllm_spans_multiple_nodes(service, total_nodes):
        return _probe_host(driver_node)
    return "localhost"


def _service_pre_command(service: ServiceConfig) -> str:
    """The service's own pre_command, with any exports its role requires in front."""
    if not isinstance(service, VllmServiceConfig):
        return service.pre_command
    nixl = _nixl_pre_command(service)
    if not nixl:
        return service.pre_command
    return f"{nixl}\n{service.pre_command}" if service.pre_command else nixl


def _with_resume_flag(run: dict[str, Any], resumable: bool) -> dict[str, Any]:
    """Auto-enable `gym eval run`'s own cache-based resume when the auto-resume chain is on.

    A no-op on the chain's cold (first) run -- rollout_collection.py falls back to a fresh run
    when the cache files don't exist yet -- and a no-op if the caller already set the key.
    """
    if resumable and "resume_from_cache" not in run:
        return {**run, "resume_from_cache": True}
    return run


def planned_log_sources(config: SubmitConfig, compute: SlurmComputeConfig) -> list[LogSource]:
    """The logs `build_sbatch_script` makes a job write: the driver's, then one per service step.

    Steps are named as the script names them: the telemetry collector when it is on, a ray service's
    head and each of its worker steps, and every other service, including a vllm_pd service's tiers
    and router, by its name in `deployed_services`. Locations keep the job id placeholder.
    """
    steps = [COLLECTOR_SERVICE_NAME] if otel_active(config) else []
    for name, service in config.deployed_services.items():
        steps += _ray_steps(name, service, config, compute) if isinstance(service, RayServiceConfig) else [name]
    return [
        LogSource(name=DRIVER_STEP, kind="driver", location=log_path(DRIVER_STEP, JOB_ID_PLACEHOLDER)),
        *(LogSource(name=step, kind="service", location=log_path(step, JOB_ID_PLACEHOLDER)) for step in steps),
    ]


def build_sbatch_script(
    config: SubmitConfig,
    benchmark_name: str,
    benchmark: BenchmarkRunConfig,
    compute: SlurmComputeConfig,
    remote_bench_dir: Path,
) -> str:
    directives = _render_directives(compute, remote_bench_dir, benchmark_name)

    resume = benchmark.resume_config
    resume_prologue = render_resume_prologue(resume) if resume else ""

    total_nodes, total_ntasks = _node_totals(compute)
    is_multi_node = total_nodes > 1
    gpus_per_node_values = [
        pool.gpus_per_node for pool in compute.node_pools.values() if pool.gpus_per_node is not None
    ]

    ray_prelude = "\n".join(
        block
        for block in (
            render_ray_prelude()
            if any(_vllm_spans_multiple_nodes(s, total_nodes) for s in config.deployed_services.values())
            else "",
            _render_pool_nodes(config, compute, is_multi_node),
            _render_ray_head_addresses(config, compute),
        )
        if block
    )

    exports = effective_exports(config, benchmark_name)
    # What a follow-up of a complete run still has to do (see render_resume_prologue) decides which services it starts.
    finishes_end_steps = resume is not None and bool(exports or benchmark.reverify)
    reverify_services = _reverify_services(config, benchmark, remote_bench_dir)

    def when_needed(service_name: str, block: str) -> str:
        if not finishes_end_steps:
            return block
        not_needed = "_gym_exports_only" if service_name in reverify_services else "_gym_end_steps_only"
        return f'if [[ -z "${not_needed}" ]]; then\n{block}\nfi'

    offsets = _pool_offsets(compute)
    observed = otel_active(config)
    instrumented = gym_telemetry_active(config)

    driver_node = _driver_node(config, compute) if is_multi_node else None
    service_commands = "\n\n".join(
        (
            [
                _render_collector_service(
                    config,
                    remote_bench_dir,
                    is_multi_node=is_multi_node,
                    driver_node=driver_node,
                    account=compute.account,
                )
            ]
            if observed
            else []
        )
        + [
            when_needed(
                name,
                _render_service_command(
                    name,
                    service.container,
                    _build_service_command(
                        service,
                        _build_nodes(service, compute, total_nodes),
                        gpus_per_node_values,
                        offsets,
                    ),
                    service.env or None,
                    service.mounts or None,
                    # Only services that actually span multiple nodes need --nodes/--ntasks - not every
                    # service in a multi-node job (e.g. a plain Ray head service runs on a single node
                    # regardless of how many nodes the overall job spans). A pinned service always gets
                    # them, so the node list and the step size agree.
                    nodes=_srun_nodes(service, compute, total_nodes),
                    ntasks=_srun_ntasks(service, compute, total_nodes, total_ntasks),
                    pre_command=_service_pre_command(service),
                    nodelist=_service_nodelist(service, driver_node, total_nodes),
                    account=compute.account,
                ),
            )
            for name, service in (
                (name, _with_vllm_traces(name, service, config, compute, driver_node))
                for name, service in config.deployed_services.items()
            )
            if not isinstance(service, RayServiceConfig)
        ]
        + [
            when_needed(name, _render_ray_service(name, service, config, compute, driver_node))
            for name, service in config.deployed_services.items()
            if isinstance(service, RayServiceConfig)
        ]
    )

    # The collector is waited for where it starts (see _render_collector_service).
    health_checks = "\n\n".join(
        [
            when_needed(
                name,
                render_health_check(
                    name,
                    service.health_check.port,
                    service.health_check.path,
                    service.health_check.timeout_seconds,
                    _health_check_host(service, config, compute, driver_node, total_nodes),
                ),
            )
            for name, service in config.deployed_services.items()
            if service.health_check
        ]
        + [
            when_needed(
                name,
                render_health_check(
                    f"{name}-node{i}",
                    service.health_check.port,
                    service.health_check.path,
                    service.health_check.timeout_seconds,
                    _probe_host(start + i),
                ),
            )
            for name, service in config.deployed_services.items()
            if isinstance(service, VllmNodeServiceConfig) and service.server_per_node and service.health_check
            for start, count in [offsets[service.node_pool]]
            for i in range(1, count)
        ]
    )

    gi = config.driver.gym_install

    prepare_cmd = None
    if benchmark.prepare:
        prepare_cmd = "gym eval prepare " + " ".join(flatten_run_args(benchmark.prepare))

    # ABSOLUTE, not relative. The driver `cd`s into the Gym checkout so that a
    # benchmark's own relative `prepare_script` / `jsonl_fpath` resolve, which
    # means a relative output path would write every artifact inside that
    # checkout instead of the job directory -- the run completes, exits 0, and
    # leaves nothing behind. Making the OUTPUT absolute is what keeps artifacts
    # in the job directory without constraining cwd.
    output_path = f"+output_jsonl_fpath={remote_bench_dir}/{ARTIFACTS_DIRNAME}/{ROLLOUTS_FILENAME}"
    policy_type = config.driver.policy_model_type
    extra_flags = [f"--model-type {shlex.quote(policy_type)}"] if config.driver.policy_model and policy_type else []
    driver_env = dict(config.driver.env)
    if instrumented:
        driver_env = {
            **driver_telemetry_env(
                remote_bench_dir.parent.name, config.otel.gym_span_groups, logs=config.otel.gym_logs
            ),
            **driver_env,
        }
    if benchmark.command is None:
        run_args = _with_default_capture_dir(benchmark.run, remote_bench_dir)
        run_args.setdefault("require_complete", True)
        run_args = _with_resume_flag(run_args, resume is not None)
        # A task target goes first (`gym eval run` reads its first bare token as TARGET), and its rows live in the
        # job directory, not in the fresh checkout this allocation works in.
        target_args = render_target_args(
            benchmark.target,
            agent=benchmark.agent,
            sandbox=benchmark.sandbox,
            output_root=f"{remote_bench_dir}/{ARTIFACTS_DIRNAME}/harbor",
            run=run_args,
        )
        gym_cmd = render_gym_cmd(
            "eval run", "GYM_CMD", target_args + [output_path] + extra_flags + flatten_run_args(run_args)
        )
        # A job queued by `gym eval resubmit` resets the attempt budget and enables resume before exporters open:
        # a fresh start would delete the run's rollouts, whatever its original config says.
        # The auto-resume prologue, when there is one, has moved the variables into `_gym_resubmit` and
        # `_gym_keep_budget`. A `--recover` job only resumes: its attempts keep counting from the last resubmit.
        gym_cmd += (
            f'\nif [ "${{_gym_resubmit:-${{{RESUBMIT_ENV}:-}}}}" = 1 ]; then '
            f'if [ "${{_gym_keep_budget:-${{{KEEP_BUDGET_ENV}:-}}}}" = 1 ]; then GYM_CMD+=(++resume_from_cache=True); '
            "else GYM_CMD+=(++resubmit=True ++resume_from_cache=True); fi; fi"
        )
        if finishes_end_steps:
            # A complete run is never started fresh, which would delete its rollouts. Once its evaluation has succeeded,
            # the driver goes straight to the later steps, and the marker keeps the watch from missing the services.
            gym_cmd += (
                f'\nif [[ -n "$_gym_end_steps_only" ]]; then GYM_CMD=(true); : > "${EVAL_SUCCEEDED_MARKER_ENV}"; '
                'elif [[ -n "$_gym_open_steps" ]]; then GYM_CMD+=(++resume_from_cache=True); fi'
            )
    else:
        # A command replaces `gym eval run`, so the run args it would have carried
        # have nowhere to go. What the script still needs is where to write and how
        # to reach the policy, which it gets as environment variables rather than
        # as a calling convention it would have to parse.
        gym_cmd = ""
        driver_env |= _command_env(benchmark, remote_bench_dir)
    # Host PWD can resolve to an alias that is absent from the container bind mounts.
    driver_env["NEMO_GYM_BENCH_DIR"] = str(remote_bench_dir)
    # `evalrdl` uploads the benchmark's directory, which must hold the telemetry by then.
    flush_before_exports = observed and "evalrdl" in exports
    export_tail = (
        render_export_tail(
            remote_bench_dir,
            [
                (
                    name,
                    flatten_export_args(
                        export_run_settings(
                            name,
                            settings,
                            benchmark_name=benchmark_name,
                            gym_job_id=remote_bench_dir.parent.name,
                            bench_dir=remote_bench_dir,
                        )
                    ),
                )
                for name, settings in exports.items()
            ],
            reverify_steps(benchmark, remote_bench_dir),
            # Both parts of the stop, and some time for the two sides to see each other's files.
            FINAL_SCRAPE_GRACE_SECONDS + SHUTDOWN_WAIT_SECONDS + 30 if flush_before_exports else None,
        )
        if exports or benchmark.reverify
        else None
    )
    extras = tuple(
        dict.fromkeys(
            ((GYM_TELEMETRY_EXTRA,) if instrumented else ())
            + exporter_extras(benchmark.run)
            + export_install_extras(list(exports))
            + gitlab_storage_extras(benchmark.prepare)
            + gitlab_storage_extras(benchmark.run)
            # The driver builds pinned harnesses even when the pin is only in a benchmark config.
            + ("sandbox",)
        )
    )
    if prepare_cmd and finishes_end_steps:
        # The exports read what the run saved, not the prepared data.
        prepare_cmd = f'[ -n "${{{EXPORTS_ONLY_ENV}:-}}" ] || {prepare_cmd}'
        driver_env[EXPORTS_ONLY_ENV] = f"{RUNTIME_ENV_PREFIX}_gym_exports_only"
    if export_tail is not None:
        # One file per attempt, so the marker of an earlier attempt of this run never counts for this one.
        driver_env = {**driver_env, EVAL_SUCCEEDED_MARKER_ENV: f"{RUNTIME_ENV_PREFIX}{EVAL_SUCCEEDED_MARKER_ENV}"}
    if flush_before_exports:
        driver_env = {**driver_env, TELEMETRY_FLUSH_ENV: f"{RUNTIME_ENV_PREFIX}{TELEMETRY_FLUSH_ENV}"}
    entrypoint = render_driver_entrypoint(
        repo=gi.repo if gi else None,
        ref=gi.ref if gi else None,
        prepare_cmd=prepare_cmd,
        command=benchmark.command,
        record_install_failure=resume is not None,
        extras=extras,
        export_tail=export_tail,
    )
    prepare_command = ""
    driver_env_prefix = _resolve_env(driver_env) if driver_env else ""
    # Where this allocation's driver leaves the kind of a failure the next segment would repeat (see resume_script).
    failure_file = (
        f'{DRIVER_FAILURE_ENV}={shlex.quote(str(remote_bench_dir / DRIVER_FAILURE_NAME))}."$SLURM_JOB_ID" '
        if resume
        else ""
    )
    driver_node_flags = (
        f' --nodelist="${{gym_nodes[{driver_node}]}}" --nodes=1 --ntasks=1' if driver_node is not None else ""
    )
    # The driver writes everything relative to the job directory -- `output_path`
    # above is `artifacts/rollouts.jsonl`. `#SBATCH --chdir` sets the cwd of the
    # BATCH script on the host, but inside a Pyxis container the cwd is whatever
    # the image declares and the job directory is not visible at all unless it is
    # mounted. Without both of these the run completes cleanly, exits 0, and
    # writes every artifact into the container's ephemeral overlay, which is
    # discarded on exit: no rollouts, no metrics, no preprocessed data, and
    # nothing to say so. Logs survive only because srun resolves `--output` on
    # the host, which is what makes the loss so easy to miss.
    driver_mounts = [*config.driver.mounts, f"{remote_bench_dir}:{remote_bench_dir}"]
    driver_mounts_flag = f" --container-mounts={','.join(shlex.quote(m) for m in driver_mounts)}"
    driver_srun = (
        f"{driver_env_prefix}{failure_file}srun --overlap --no-container-mount-home{driver_node_flags}{driver_mounts_flag}"
        f" --account={shlex.quote(compute.account)} --container-image={shlex.quote(config.driver.container)} "
        f"--output={log_path(DRIVER_STEP, _RUNTIME_JOB_ID)} {entrypoint}"
    )
    if resume and benchmark.command is None:
        # Run only the saved-state reader, with the same pinned install, image and mounted artifacts as the
        # driver. This step precedes every service; plain host Python need not have Gym installed.
        # The run's recovery_outcome_policy, when set, is the seventh argument: a continuation decides with it.
        # The pinned install may predate the move to nemo_gym.eval.recovery: then it imports the old planner path.
        policy = resume.recovery_outcome_policy
        admission_python = (
            "import importlib, importlib.util, sys; "
            "admission = ('nemo_gym.eval.recovery.continuation' if importlib.util.find_spec('nemo_gym.eval') "
            "and importlib.util.find_spec('nemo_gym.eval.recovery') else 'nemo_gym.orchestration.recovery'); "
            "continuation_admission = importlib.import_module(admission).continuation_admission; "
            "print('__GYM_CONTINUATION:' + continuation_admission(sys.argv[1], int(sys.argv[2]), "
            "None if sys.argv[3] == 'None' else float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]"
            + (", sys.argv[7]" if policy is not None else "")
            + "))"
        )
        cap = _walltime_to_seconds(resume.max_walltime) if resume.max_walltime is not None else None
        admission_entrypoint = render_driver_entrypoint(
            repo=gi.repo if gi else None,
            ref=gi.ref if gi else None,
            prepare_cmd=None,
            command=f"python -c {shlex.quote(admission_python)} {shlex.quote(str(remote_bench_dir))} "
            # The configured cap: the reader adds the recorded extension itself.
            f'{resume.max_retries} {cap} "$GYM_PREVIOUS_EXIT_CODE" "$GYM_PREVIOUS_JOB_ID" "$GYM_PREVIOUS_STATE"'
            + (f" {shlex.quote(json.dumps(policy, sort_keys=True))}" if policy is not None else ""),
        )
        admission_command = (
            f'{driver_env_prefix}GYM_PREVIOUS_STATE="$_prev_state" GYM_PREVIOUS_JOB_ID="$_prev_slurm_job_id" GYM_PREVIOUS_EXIT_CODE="$_gym_exit_code" srun --overlap --nodes=1 --ntasks=1 '
            f"--no-container-mount-home{driver_mounts_flag} --account={shlex.quote(compute.account)} "
            f"--container-image={shlex.quote(config.driver.container)} {admission_entrypoint}"
        )
        resume_prologue = render_resume_prologue(
            resume,
            admission_command=admission_command,
            reverify_steps=tuple(benchmark.reverify),
            exports=tuple(exports),
        )

    # Every service step but the collector, whose loss costs telemetry, not the run.
    watched = [
        step
        for name, service in config.deployed_services.items()
        for step in (_ray_steps(name, service, config, compute) if isinstance(service, RayServiceConfig) else [name])
    ]
    marker_definition = (
        f'{EVAL_SUCCEEDED_MARKER_ENV}={shlex.quote(str(remote_bench_dir / EVAL_SUCCEEDED_FILENAME))}".${{SLURM_JOB_ID}}"\n'
        if export_tail is not None
        else ""
    )
    md_stats = compute.lustre_md_stats
    driver_command = (
        marker_definition
        + (_render_collector_flush_on_request(config, remote_bench_dir, driver_node) if flush_before_exports else "")
        + (f"{gym_cmd}\n" if gym_cmd else "")
        + (f"_gym_md_stats {SERVICES_READY}\n" if md_stats else "")
        + _render_watched_driver(driver_srun, watched)
        + (f"\n_gym_md_stats {DRIVER_END}" if md_stats else "")
    )
    if resume:
        # A job that finished the run cancels the follow-up and sentinel it queued; its status stays the driver's.
        driver_command += "\n" + render_resume_epilogue()
    end_snapshot = f"_gym_md_stats {END}\n" if md_stats else ""
    if observed:
        driver_command += "\n" + _render_collector_shutdown(
            config, remote_bench_dir, driver_node, before_exit=end_snapshot, flush_on_request=flush_before_exports
        )
    elif md_stats:
        # The snapshot returns the status before it, so the job's exit status is unchanged.
        driver_command += "\n" + end_snapshot.rstrip()
    if md_stats:
        resume_prologue = "\n\n".join(
            part
            for part in (resume_prologue, _render_lustre_md_stats_start(compute, remote_bench_dir, total_nodes))
            if part
        )

    # Ahead of the prologue, so the chain's checks and the follow-up it queues already see the re-read values.
    resume_prologue = "\n\n".join(part for part in (_render_env_file_read(compute), resume_prologue) if part)

    return _SCRIPT_TEMPLATE.format(
        directives=directives,
        resume_prologue=resume_prologue,
        ray_prelude=ray_prelude,
        service_commands=service_commands,
        health_checks=health_checks,
        prepare_command=prepare_command,
        driver_command=driver_command,
    )
