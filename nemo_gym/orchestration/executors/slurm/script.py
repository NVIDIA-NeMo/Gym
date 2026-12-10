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
from nemo_gym.artifacts.run_files import ARTIFACTS_DIRNAME
from nemo_gym.config.global_config import MODEL_CALL_CAPTURE_DIR_KEY_NAME, OBSERVABILITY_ENABLED_KEY_NAME
from nemo_gym.data.gitlab_utils import gitlab_storage_extras
from nemo_gym.eval.recovery.markers import DRIVER_FAILURE_ENV
from nemo_gym.orchestration.api import BenchmarkRunConfig, NodePool, SlurmComputeConfig, SubmitConfig
from nemo_gym.orchestration.config_base import RUNTIME_ENV_PREFIX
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
    EVAL_SUCCEEDED_MARKER_ENV,
    bash_var,
    render_driver_entrypoint,
    render_export_tail,
    render_gym_cmd,
    render_health_check,
    render_lustre_md_stats_prelude,
    render_ray_prelude,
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
from nemo_gym.orchestration.jobs import EVAL_SUCCEEDED_FILENAME, LOGS_DIRNAME, ROLLOUTS_FILENAME, LogSource
from nemo_gym.orchestration.plan import LaunchSpec, Plan, Process
from nemo_gym.orchestration.planner import driver_node, plan_slurm, pool_offsets
from nemo_gym.orchestration.service_refs import service_host_env_var, service_port_env_var
from nemo_gym.orchestration.services import (
    DeclarativeServiceConfig,
    RayServiceConfig,
    ServiceConfig,
    VllmNodeServiceConfig,
    VllmPDTierConfig,
    VllmServiceConfig,
    component_step_name,
    effective_ray_serve,
    ray_head_address_var,
    ray_workers_var,
    walk_components,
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


# Resolves the allocation's node list so a router can address each tier's head by
# the pool offset the tier is pinned to. `scontrol show hostnames` expands the
# compact nodelist into one hostname per line, in allocation order -- the same
# order --relative counts in.
NODE_LIST_PRELUDE = 'gym_nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))'


_NODE_ARRAY = NODE_LIST_PRELUDE


def pool_nodes_var(pool: str) -> str:
    """The env var build_sbatch_script exports with a node pool's comma-separated hosts."""
    return f"GYM_POOL_{bash_var(pool)}_NODES"


def _places_services(config: SubmitConfig, is_multi_node: bool) -> bool:
    """Whether the script declares the allocation's host array to place services with."""
    return is_multi_node or any(s.node_pool for s in config.deployed_services.values())


def _render_gym_exports(config: SubmitConfig, compute: SlurmComputeConfig) -> list[str]:
    """The exports every step sees: each allocation node, and the host and port of every component.

    A component's host is its pool's first node, or the driver's node when it is not pinned, which is where
    the driver reaches it. They are what a `service:` reference or a front reads, instead of working out
    placement for itself.
    """
    offsets = _pool_offsets(compute)
    driver_node = _driver_node(config, compute)
    total_nodes, _ = _node_totals(compute)
    lines = ["# Gym exports: the allocation's nodes, and the host and port of every component."]
    lines += [f'export GYM_NODE_{i}="${{gym_nodes[{i}]}}"' for i in range(_node_totals(compute)[0])]
    for name, service in config.services.items():
        if isinstance(service, DeclarativeServiceConfig):
            continue
        for path, part in walk_components(name, service):
            if part.node_pool is not None:
                node = offsets[part.node_pool][0]
            else:
                api_node = (
                    _vllm_api_node(part, compute, driver_node, total_nodes)
                    if isinstance(part, VllmServiceConfig)
                    else None
                )
                node = driver_node if api_node is None else api_node
            lines.append(f'export {service_host_env_var(path)}="${{gym_nodes[{node}]}}"')
            lines.append(f"export {service_port_env_var(path)}={part.port}")
    if otel_active(config):
        lines.append(f'export GYM_OTEL_COLLECTOR_HOST="${{gym_nodes[{driver_node}]}}"')
    return lines


def _render_pool_nodes(config: SubmitConfig, compute: SlurmComputeConfig, is_multi_node: bool) -> str:
    """Declare the allocation's hosts, and export each node pool's, for --nodelist."""
    if not _places_services(config, is_multi_node):
        return ""
    lines = [_NODE_ARRAY, *_render_gym_exports(config, compute)]
    offsets = _pool_offsets(compute)
    for name, (start, count) in offsets.items():
        if count:
            lines.append(f'export {pool_nodes_var(name)}="$(IFS=,; echo "${{gym_nodes[*]:{start}:{count}}}")"')
    for service in config.deployed_services.values():
        if isinstance(service, VllmNodeServiceConfig) and service.server_per_node:
            start, count = offsets[service.node_pool]
            lines.extend(f'export {service.node_host_var(i)}="${{gym_nodes[{start + i}]}}"' for i in range(count))
    return "\n".join(lines)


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


def _launch_specs(
    config: SubmitConfig, compute: SlurmComputeConfig, plan: Plan, driver_node: int | None
) -> list[tuple[str, list[LaunchSpec]]]:
    """Every deployed component's launch specs, as (component path, specs), in declaration order."""
    launched = []
    for name, service in config.services.items():
        if isinstance(service, DeclarativeServiceConfig):
            continue
        for path, part in walk_components(name, service):
            part = _with_vllm_traces(component_step_name(path), part, config, compute, driver_node)
            launched.append((path, part.launch(plan.component(path), plan)))
    return launched


def _ray_worker_vars(config: SubmitConfig, compute: SlurmComputeConfig) -> dict[tuple[int, int], str]:
    """The variable each ray worker node range is exported as, by (first node, count)."""
    head_node = _driver_node(config, compute)
    return {
        (start, count): ray_workers_var(name, pool)
        for name, service in config.deployed_services.items()
        if isinstance(service, RayServiceConfig)
        for pool, (start, count) in _ray_worker_ranges(service, compute, head_node).items()
    }


def _step_nodes(
    process: Process,
    compute: SlurmComputeConfig,
    total_nodes: int,
    total_ntasks: int,
    worker_vars: dict[tuple[int, int], str],
) -> tuple[int | None, int | None, str | None]:
    """The `--nodes`, `--ntasks` and `--nodelist` of a process's step, from the nodes the plan gave it.

    A whole pool is named by its pool variable. A process on every node of a multi-node job needs no list. A single
    node of a multi-node job is named by its index. A single-node job places nothing.
    """
    count = len(process.nodes)
    if process.pool is not None:
        pool = compute.node_pools[process.pool]
        return count, count * (process.tasks_per_node or pool.ntasks_per_node), pool_nodes_var(process.pool)
    if total_nodes > 1 and count == total_nodes:
        return total_nodes, total_ntasks, None
    if (worker_var := worker_vars.get((process.nodes[0], count))) is not None:
        return count, count * (process.tasks_per_node or 1), worker_var
    if total_nodes > 1:
        return 1, 1, f"gym_nodes[{process.nodes[0]}]"
    return None, None, None


def _render_launch(
    spec: LaunchSpec,
    compute: SlurmComputeConfig,
    worker_vars: dict[tuple[int, int], str],
) -> str:
    """One srun step per process of the spec."""
    total_nodes, total_ntasks = _node_totals(compute)
    steps = []
    for process in spec.processes:
        nodes, ntasks, nodelist = _step_nodes(process, compute, total_nodes, total_ntasks, worker_vars)
        steps.append(
            _render_service_command(
                spec.name,
                spec.container,
                process.command,
                spec.env or None,
                spec.mounts or None,
                nodes=nodes,
                ntasks=ntasks,
                pre_command=process.pre_command,
                nodelist=nodelist,
                account=compute.account,
            )
        )
    return "\n\n".join(steps)


def _health_checks(specs: list[LaunchSpec]) -> list[str]:
    """The waits for the specs' health targets, then the per-node probes of services that run one server per node."""
    first = [
        render_health_check(
            spec.name,
            spec.health.port,
            spec.health.path,
            spec.health.timeout_seconds,
            _probe_host(spec.processes[spec.health.serving_process].nodes[0]),
        )
        for spec in specs
        if spec.health is not None
    ]
    per_node = [
        render_health_check(
            f"{spec.name}-node{i}",
            spec.health.port,
            spec.health.path,
            spec.health.timeout_seconds,
            _probe_host(node),
        )
        for spec in specs
        if spec.health is not None and spec.health.every_node
        for i, node in enumerate(spec.processes[spec.health.serving_process].nodes)
        if i > 0
    ]
    return first + per_node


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
    config: SubmitConfig, remote_bench_dir: Path, driver_node: int | None = None, *, before_exit: str = ""
) -> str:
    """Run after the driver: one more scrape interval so the final counters are seen, then a
    graceful stop, keeping the driver's exit code. `before_exit` runs last, just before the exit.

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
        "DRIVER_RC=$?\n"
        f"sleep {FINAL_SCRAPE_GRACE_SECONDS}\n"
        f"{signal} || true\n"
        f"for _i in $(seq 1 {SHUTDOWN_WAIT_SECONDS}); do kill -0 {pid} 2>/dev/null || break; sleep 1; done\n"
        f"kill -TERM {pid} 2>/dev/null || true\n"
        f"{before_exit}"
        "exit $DRIVER_RC"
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
    return pool_offsets(compute)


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
    return driver_node(config, compute)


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
        return {**run, MODEL_CALL_CAPTURE_DIR_KEY_NAME: str(remote_bench_dir / "model-calls")}
    return run


# Set for each reverify step: the run's rollouts file, so a resources server can read what /verify is not sent
# (the saved rewards, for instance) from its config with ${oc.env:NEMO_GYM_REVERIFY_SOURCE_ROLLOUTS}.
REVERIFY_SOURCE_ROLLOUTS_ENV = "NEMO_GYM_REVERIFY_SOURCE_ROLLOUTS"


def reverify_steps(benchmark: BenchmarkRunConfig, remote_bench_dir: Path) -> list[tuple[str, str, str]]:
    """(step name, shell-quoted output path, command) for each reverify step of a benchmark."""
    artifacts = remote_bench_dir / ARTIFACTS_DIRNAME
    rollouts = shlex.quote(str(artifacts / ROLLOUTS_FILENAME))
    inputs = shlex.quote(str(artifacts / "rollouts_materialized_inputs.jsonl"))
    steps = []
    for name, step in benchmark.reverify.items():
        output = shlex.quote(str(artifacts / f"rollouts_{name}.jsonl"))
        command = " ".join(
            [
                f"{REVERIFY_SOURCE_ROLLOUTS_ENV}={rollouts}",
                "gym eval reverify",
                *(f"--config {shlex.quote(path)}" for path in step.config),
                f"--inputs {inputs}",
                f"--rollouts {rollouts}",
                f"--output {output}",
                *flatten_export_args(step.overrides),
            ]
        )
        steps.append((name, output, command))
    return steps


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


def _vllm_spans_multiple_nodes(service: ServiceConfig, total_nodes: int) -> bool:
    # Node count alone determines this: multi-node compute always spans a vLLM service across nodes.
    # Non-vLLM services (e.g. a plain Ray head) never span nodes this way.
    return isinstance(service, VllmServiceConfig) and total_nodes > 1


def _probe_host(node: int) -> str:
    """How the batch script, which runs on the allocation's first node, reaches `node`."""
    return "localhost" if node == 0 else f"${{gym_nodes[{node}]}}"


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
    for _, specs in _launch_specs(config, compute, plan_slurm(config, compute), None):
        steps += [spec.name for spec in specs]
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
    # Placement, the driver's node and the collector's labels follow this job's own policy binding.
    config = config.model_copy(
        update={"driver": config.driver.model_copy(update={"benchmarks": {benchmark_name: benchmark}})}
    )
    directives = _render_directives(compute, remote_bench_dir, benchmark_name)

    resume = benchmark.resume_config
    resume_prologue = render_resume_prologue(resume) if resume else ""

    total_nodes, total_ntasks = _node_totals(compute)
    is_multi_node = total_nodes > 1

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

    offsets = _pool_offsets(compute)
    observed = otel_active(config)
    instrumented = gym_telemetry_active(config)

    driver_node = _driver_node(config, compute) if is_multi_node else None

    plan = plan_slurm(config, compute)
    launched = _launch_specs(config, compute, plan, driver_node)
    worker_vars = _ray_worker_vars(config, compute)

    def _after_components(path: str, step: str) -> str:
        """`step`, preceded by the health waits of its components when its front has `start: after_components`."""
        service = config.services.get(path)
        if service is None or service.health_check is None or service.health_check.start != "after_components":
            return step
        waits = [
            render_health_check(
                component_step_name(part_path),
                part.health_check.port,
                part.health_check.path,
                part.health_check.timeout_seconds,
                _probe_host(plan.component(part_path).nodes[0]),
            )
            for part_path, part in walk_components(path, service)[:-1]
            if part.health_check
        ]
        for part_path, part in walk_components(path, service)[:-1]:
            if getattr(part, "server_per_node", False) and part.health_check:
                waits += [
                    render_health_check(
                        f"{component_step_name(part_path)}-node{i}",
                        part.health_check.port,
                        part.health_check.path,
                        part.health_check.timeout_seconds,
                        _probe_host(node),
                    )
                    for i, node in enumerate(plan.component(part_path).nodes)
                    if i > 0
                ]
        return "\n".join([*waits, step])

    # Ray services start after every other service, as they always have.
    ray_paths = {
        path
        for name, service in config.services.items()
        if not isinstance(service, DeclarativeServiceConfig)
        for path, part in walk_components(name, service)
        if isinstance(part, RayServiceConfig)
    }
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
            _after_components(path, _render_launch(spec, compute, worker_vars))
            for path, specs in launched
            if path not in ray_paths
            for spec in specs
        ]
        + [
            _render_launch(spec, compute, worker_vars)
            for path, specs in launched
            if path in ray_paths
            for spec in specs
        ]
    )

    # The collector is waited for where it starts (see _render_collector_service).
    health_checks = "\n\n".join(_health_checks([spec for _, specs in launched for spec in specs]))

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
    policy_type = benchmark.policy_model_type
    extra_flags = [f"--model-type {shlex.quote(policy_type)}"] if policy_type else []
    driver_env = dict(config.driver.env)
    for name in config.deferred_host_services:
        # The host is the node answering the service's API, which only the running job knows.
        service = config.services[name]
        if service.node_pool is not None:
            first_node = offsets[service.node_pool][0]
        else:
            first_node = _vllm_api_node(service, compute, driver_node, total_nodes) or 0
        driver_env[service_host_env_var(name)] = f"{RUNTIME_ENV_PREFIX}gym_nodes[{first_node}]"
    for var in config.runtime_api_key_vars:
        driver_env.setdefault(var, f"{RUNTIME_ENV_PREFIX}{var}")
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
    else:
        # A command replaces `gym eval run`, so the run args it would have carried
        # have nowhere to go. What the script still needs is where to write and how
        # to reach the policy, which it gets as environment variables rather than
        # as a calling convention it would have to parse.
        gym_cmd = ""
        driver_env |= _command_env(benchmark, remote_bench_dir)
    # Host PWD can resolve to an alias that is absent from the container bind mounts.
    driver_env["NEMO_GYM_BENCH_DIR"] = str(remote_bench_dir)
    exports = effective_exports(config, benchmark_name)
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
        )
    )
    if export_tail is not None:
        # One file per attempt, so the marker of an earlier attempt of this run never counts for this one.
        driver_env = {**driver_env, EVAL_SUCCEEDED_MARKER_ENV: f"{RUNTIME_ENV_PREFIX}{EVAL_SUCCEEDED_MARKER_ENV}"}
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
        resume_prologue = render_resume_prologue(resume, admission_command=admission_command)

    # Every service step but the collector, whose loss costs telemetry, not the run.
    watched = [spec.name for _, specs in launched for spec in specs]
    marker_definition = (
        f'{EVAL_SUCCEEDED_MARKER_ENV}={shlex.quote(str(remote_bench_dir / EVAL_SUCCEEDED_FILENAME))}".${{SLURM_JOB_ID}}"\n'
        if export_tail is not None
        else ""
    )
    md_stats = compute.lustre_md_stats
    driver_command = (
        marker_definition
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
            config, remote_bench_dir, driver_node, before_exit=end_snapshot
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
