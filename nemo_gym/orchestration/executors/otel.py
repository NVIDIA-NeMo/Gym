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

"""The OpenTelemetry collector that runs beside every benchmark job.

One collector per benchmark job, in its own `srun --overlap` step like any other service. It
scrapes each model service's Prometheus `/metrics` on localhost, accepts OTLP from the job's own
processes, stamps the resource attributes the shared dashboards filter on (`user`, `run_id`,
`slurm_job_id`, plus `benchmark`, `cluster`, `model`), and exports to the configured OTLP/HTTP
endpoint (when remote export is enabled) and to `<job dir>/otel/*.jsonl` (written node-local, copied when it stops).

The local `metrics.jsonl` is a lighter copy than the remote export, because node_exporter's full output made up about
90% of its bytes (several GiB per run) and is node health rather than benchmark performance:
- node_exporter metrics outside `otel.local_node_metrics` (CPU time, load, memory, pressure stall, network and
  InfiniBand byte totals by default) are dropped from it. `local_node_metrics: null` keeps all of them, and
  `local_node_metrics_extra` adds patterns;
- the `span_metrics` connector feeds only the remote export, since the same call counts and durations come from
  the spans in `traces.jsonl`.
The remote export is unchanged.

The ingest token travels twice, as the HTTP `Authorization` header and as an `Authorization`
resource attribute: a routing proxy in front of the backend resolves the tenant from the
attribute and silently drops payloads without it while still answering 200.
"""

import getpass
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.plan import DRIVER_COMPONENT, CollectorRef, Plan, RequestIdSource
from nemo_gym.orchestration.service_refs import service_host_env_var
from nemo_gym.orchestration.services import DeclarativeServiceConfig, component_step_name, walk_components
from nemo_gym.telemetry.endpoints import ROLLOUT_ID_ATTRIBUTE


logger = logging.getLogger(__name__)


COLLECTOR_SERVICE_NAME = "otel_collector"
COLLECTOR_DIR = "otel"
COLLECTOR_CONFIG_NAME = "collector.yaml"
# The collector runs a node-local copy of its binary and writes its jsonl there, never on shared storage;
# its step appends the files into `<job dir>/otel/` when it stops. The step exports the directory in this variable.
COLLECTOR_LOCAL_DIR_PREFIX = "/tmp/gym-otel-"
COLLECTOR_LOCAL_DIR_ENV = "GYM_OTEL_LOCAL_DIR"
COLLECTOR_FILE_SIGNALS = ("metrics", "traces", "logs")
# Each job picks its own collector ports at startup, so two jobs on one node never share a collector. job.sh
# exports them in these variables, with OTEL_EXPORTER_OTLP_ENDPOINT for Gym's servers; every step inherits them from
# the batch shell, so no staged task environment names them and a job.sh that predates them still loads.
COLLECTOR_GRPC_PORT_ENV = "GYM_OTEL_GRPC_PORT"
COLLECTOR_HTTP_PORT_ENV = "GYM_OTEL_HTTP_PORT"
COLLECTOR_HEALTH_PORT_ENV = "GYM_OTEL_HEALTH_PORT"
# Below the clusters' ephemeral range (ip_local_port_range 9000-65000), where an outgoing connection on the node can
# hold a port and abort the collector's startup, and below the fixed ports Gym's services use there (the NIXL side
# channels from 5600, Ray's 6379 and 8265, model servers from 8000), and above the fixed ports below, which a
# job.sh from before the per-job ports still binds. Each job takes three consecutive ports: OTLP gRPC, OTLP HTTP,
# health.
COLLECTOR_PORT_RANGE = (4320, 5599)
# Only a job.sh that picks its own collector ports has this text.
COLLECTOR_PORTS_MARKER = f"export {COLLECTOR_GRPC_PORT_ENV}="
# The fixed ports a job.sh without that text gives its collector and producers (OTLP gRPC, OTLP HTTP, health).
FIXED_COLLECTOR_PORTS = (4317, 4318, 4319)
# The fixed ports under their earlier names, so existing imports keep resolving.
OTLP_GRPC_PORT, OTLP_HTTP_PORT, COLLECTOR_HEALTH_PORT = FIXED_COLLECTOR_PORTS
# What a collector on per-job ports answers its health check with once all its listeners are up. It names the job,
# so job.sh never takes another job's collector on the same ports for its own.
COLLECTOR_HEALTHY_BODY = "Gym telemetry collector of Slurm job {job_id}"
GYM_TELEMETRY_EXTRA = "telemetry"


def driver_telemetry_env(gym_job_id: str, span_groups: str, *, logs: bool = True) -> dict[str, str]:
    """Environment that switches on Gym's Lens instrumentation and points it at the collector.

    Gym reads these in every server process (`NEMO_GYM_OTEL_*` are Gym's own, the `OTEL_*` ones
    are the SDK's); an explicit value in `driver.env` wins over these. The endpoint is not here: job.sh exports
    `OTEL_EXPORTER_OTLP_ENDPOINT` for the job's own collector port.
    """
    return {
        "NEMO_GYM_OTEL_ENABLED": "1",
        "NEMO_GYM_OTEL_RUN_ID": gym_job_id,
        "NEMO_GYM_OTEL_SPAN_GROUPS": span_groups,
        "NEMO_GYM_OTEL_LOGS_ENABLED": "1" if logs else "0",
        "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
    }


# Seconds the collector keeps running after the driver exits, so one more scrape sees the final
# counters before it is asked to flush and stop.
FINAL_SCRAPE_GRACE_SECONDS = 20
# Covers the flush and the copy of the node-local jsonl into the job directory.
SHUTDOWN_WAIT_SECONDS = 120


@dataclass(frozen=True)
class ScrapeTarget:
    """One component the collector pulls metrics from."""

    # The component's step name: the `gym_service` label and the display identity of its series.
    service: str
    # The component's path: the `gym_component` label.
    component: str
    # `localhost` on the collector's own node, otherwise the collector's expansion of the component's host variable.
    host: str
    port: int
    path: str


def _host_on(node: int, collector_node: int, variable: str) -> str:
    return "localhost" if node == collector_node else f"${{env:{variable}}}"


def scrape_targets(config: SubmitConfig, plan: Plan) -> list[ScrapeTarget]:
    """The components that declare a metrics endpoint, with where they answer according to the plan."""
    collector_node = plan.component(DRIVER_COMPONENT).nodes[0]
    targets = []
    for name, service in config.services.items():
        if isinstance(service, DeclarativeServiceConfig):
            continue
        for path, part in walk_components(name, service):
            endpoint = part.metrics_endpoint()
            if endpoint is None:
                continue
            planned = plan.component(path)
            targets.append(
                ScrapeTarget(
                    service=component_step_name(path),
                    component=path,
                    host=_host_on(planned.nodes[0], collector_node, service_host_env_var(path)),
                    port=planned.ports[endpoint.port_field],
                    path=endpoint.path,
                )
            )
    return targets


def collector_host_variables(config: SubmitConfig, plan: Plan) -> list[str]:
    """The variables the collector's YAML expands (`${env:...}`) for hosts on other nodes than its own, so its step
    can list them in its environment."""
    collector_node = plan.component(DRIVER_COMPONENT).nodes[0]
    nodes = sorted({node for component in plan.components for node in component.nodes})
    found = [target.host[len("${env:") : -1] for target in scrape_targets(config, plan) if target.host != "localhost"]
    if config.otel.gpu_metrics_port is not None or config.otel.node_metrics_port is not None:
        found += [f"GYM_NODE_{node}" for node in nodes if node != collector_node]
    return list(dict.fromkeys(found))


def request_id_sources(config: SubmitConfig, plan: Plan) -> list[RequestIdSource]:
    """The distinct ways the traced services' spans carry the rollout id, for the collector's transforms."""
    if not (otel_active(config) and config.otel.traces):
        return []
    found: dict[RequestIdSource, None] = {}
    for name, service in config.services.items():
        if isinstance(service, DeclarativeServiceConfig):
            continue
        for _, part in walk_components(name, service):
            injection = part.trace_injection(CollectorRef(host="localhost", port=OTLP_HTTP_PORT), "")
            if injection is not None and injection.request_id is not None:
                found[injection.request_id] = None
    return list(found)


def otel_active(config: SubmitConfig) -> bool:
    """Enabled is enough: Gym's own servers push telemetry even when there is no local model to scrape."""
    return config.otel.enabled


def gym_telemetry_active(config: SubmitConfig) -> bool:
    """Whether the driver is instrumented with nemo-lens and pointed at the collector."""
    return config.otel.enabled and config.otel.gym_telemetry


def validate_gym_telemetry(config: SubmitConfig) -> None:
    if gym_telemetry_active(config) and config.driver.gym_install is None:
        raise ValueError(
            "otel.gym_telemetry is on but driver.gym_install is not set, so the driver cannot install "
            "Gym's telemetry extra and no Gym metrics or traces would be exported. Set driver.gym_install "
            "(repo, ref), or set `otel.gym_telemetry: false` to run the collector with engine and node "
            "metrics only."
        )


def validate_destination(config: SubmitConfig) -> None:
    """Remote export needs a destination; local collection does not."""
    if not (otel_active(config) and config.otel.remote_export):
        return
    missing = [k for k in ("endpoint", "service_name") if getattr(config.otel, k) is None]
    if missing:
        raise ValueError(
            f"The OTel collector is enabled but otel.{' and otel.'.join(missing)} is not set. "
            "Set them for this deployment, or set `otel.remote_export: false` for local collection only."
        )


def resolve_token(config: SubmitConfig) -> str | None:
    """Resolve the remote ingest token, switching to local collection with a warning if absent."""
    if not (otel_active(config) and config.otel.remote_export):
        return None
    name = config.otel.token_env
    token = os.environ.get(name)
    if not token:
        config.otel.remote_export = False
        logger.warning(
            "%r is missing or empty in the submitting shell; setting otel.remote_export=false. "
            "Telemetry will still be written to the job's otel/ directory.",
            name,
        )
    return token or None


def collector_config_path(remote_bench_dir: Path) -> Path:
    return remote_bench_dir / COLLECTOR_DIR / COLLECTOR_CONFIG_NAME


def _policy_model_name(config: SubmitConfig, benchmark_name: str) -> str | None:
    name = config.driver.benchmarks[benchmark_name].policy_service
    return config.services[name].accessors(name).model if name in config.services else None


def _collector_plan(config: SubmitConfig) -> Plan:
    from nemo_gym.orchestration.api import SlurmComputeConfig
    from nemo_gym.orchestration.planner import plan_kubernetes, plan_slurm

    compute = next(iter(config.compute.values()))
    return plan_slurm(config, compute) if isinstance(compute, SlurmComputeConfig) else plan_kubernetes(config)


def render_collector_config(
    config: SubmitConfig,
    benchmark_name: str,
    remote_bench_dir: Path,
    *,
    node_local: bool = True,
    job_ports: bool = True,
    plan: Plan | None = None,
) -> str:
    """The collector's YAML for one benchmark job.

    `run_id` is the submission's gym job id, which is the job directory's parent by construction
    (`<output_path>/<gym_job_id>/<benchmark>`); `cluster` is the sole compute key, the same value
    `SubmissionRecord.cluster` records. Values only known inside the job (`SLURM_JOB_ID`, the
    token, the node-local directory) are left as `${env:...}` for the collector to expand at startup.
    `node_local=False` writes the jsonl straight into the job directory, for a job.sh that predates the copy.
    The listener ports are the job's own, from job.sh, and the health check names the job; `job_ports=False` keeps
    the fixed ports and the default health answer that a job.sh from before the per-job ports expects.
    """
    obs = config.otel
    plan = plan if plan is not None else _collector_plan(config)
    collector_node = plan.component(DRIVER_COMPONENT).nodes[0]
    nodes = sorted({node for component in plan.components for node in component.nodes}) or [collector_node]
    health_check: dict[str, dict[str, str]] = {}
    if job_ports:
        grpc_port, http_port, health_port = (
            f"${{env:{name}}}"
            for name in (COLLECTOR_GRPC_PORT_ENV, COLLECTOR_HTTP_PORT_ENV, COLLECTOR_HEALTH_PORT_ENV)
        )
        health_check["response_body"] = {"healthy": COLLECTOR_HEALTHY_BODY.format(job_id="${env:SLURM_JOB_ID}")}
    else:
        grpc_port, http_port, health_port = FIXED_COLLECTOR_PORTS
    file_dir = f"${{env:{COLLECTOR_LOCAL_DIR_ENV}}}" if node_local else str(remote_bench_dir / COLLECTOR_DIR)
    token = f"${{env:{obs.token_env}}}"
    interval = f"{obs.scrape_interval_seconds}s"

    # The job name is what scraped data carries as `service.name`, and so becomes its display identity.
    scrape_configs = [
        {
            "job_name": f"{obs.component}/{target.service}",
            "scrape_interval": interval,
            **({"metrics_path": target.path} if target.path != "/metrics" else {}),
            "static_configs": [
                {
                    "targets": [f"{target.host}:{target.port}"],
                    "labels": {"gym_service": target.service, "gym_component": target.component},
                }
            ],
        }
        for target in scrape_targets(config, plan)
    ]
    # Node exporters keep their conventional job names so the standard DCGM / node_exporter
    # dashboards' queries apply unchanged; DCGM already labels every sample with `hpc_job`.
    for job_name, port in (("dcgm", obs.gpu_metrics_port), ("node", obs.node_metrics_port)):
        if port is not None:
            scrape_configs.append(
                {
                    "job_name": job_name,
                    "scrape_interval": interval,
                    # One target per node of the allocation: each runs its own exporters.
                    "static_configs": [
                        {"targets": [f"{_host_on(node, collector_node, f'GYM_NODE_{node}')}:{port}" for node in nodes]}
                    ],
                }
            )
    # Each producer's own `service.name` survives as the display identity before `resource` overwrites it.
    keep_display_name = (
        'set(resource.attributes["service.name.override"], resource.attributes["service.name"]) '
        'where resource.attributes["service.name.override"] == nil and resource.attributes["service.name"] != nil'
    )
    identity = {
        f"{signal}_statements": [{"context": "resource", "statements": [keep_display_name]}]
        for signal in ("metric", "trace", "log")
    }
    # vLLM names its metrics `vllm:<name>`; the shared dashboards, and Prometheus convention, use
    # `vllm_<name>`, and the backend keeps whatever name arrives. Renamed after parsing so counters
    # and histograms keep their types (Prometheus relabelling would make them untyped). `$$` escapes
    # the collector's own `${...}` expansion so the regexp groups reach OTTL intact.
    rename_colon_metrics = {
        "metric_statements": [
            {
                "context": "metric",
                "statements": ['replace_pattern(metric.name, "^([^:]+):(.+)$", "$${1}_$${2}")'],
            }
        ]
    }

    # Aggregators group on whole attributes, so an engine span's request id is copied into the key every other Gym
    # span uses. Each traced engine declares how its spans carry the rollout id; one transform per distinct
    # declaration. Request ids that are not Gym's (a plain uuid) do not match.
    engine_transforms = {}
    for index, source in enumerate(request_id_sources(config, plan)):
        pattern = source.pattern.replace("$", "$$")
        name = "transform/engine_rollout_id" + (f"_{index + 1}" if index else "")
        engine_transforms[name] = {
            "trace_statements": [
                {
                    "context": "span",
                    "statements": [
                        # Derive in the span-local cache, write only while absent: the pinned collector has no
                        # converter form of `replace_pattern`, and an id the span already carries must stay as is.
                        f'set(cache["engine_rollout_id"], attributes["{source.attribute}"]) '
                        f'where name == "{source.span_name}" and attributes["{ROLLOUT_ID_ATTRIBUTE}"] == nil '
                        f'and attributes["{source.attribute}"] != nil '
                        f'and IsMatch(attributes["{source.attribute}"], "{pattern}")',
                        f'replace_pattern(cache["engine_rollout_id"], "{pattern}", "$${{1}}") '
                        'where cache["engine_rollout_id"] != nil',
                        f'set(attributes["{ROLLOUT_ID_ATTRIBUTE}"], cache["engine_rollout_id"]) '
                        f'where attributes["{ROLLOUT_ID_ATTRIBUTE}"] == nil and cache["engine_rollout_id"] != nil',
                    ],
                }
            ]
        }

    attributes = [
        *([("service.name", obs.service_name, "upsert")] if obs.service_name is not None else []),
        ("user", getpass.getuser(), "upsert"),
        ("run_id", remote_bench_dir.parent.name, "upsert"),
        ("slurm_job_id", "${env:SLURM_JOB_ID}", "upsert"),
        ("benchmark", benchmark_name, "upsert"),
        ("cluster", next(iter(config.compute)), "upsert"),
    ]
    model = _policy_model_name(config, benchmark_name)
    if model:
        attributes.append(("model", model, "upsert"))
    resource_actions = [{"key": k, "value": v, "action": a} for k, v, a in attributes]
    # `${env:SLURM_JOB_ID}` expands to a bare number, which the collector types as an int;
    # dashboards match it as a label string.
    resource_actions.append({"key": "slurm_job_id", "action": "convert", "converted_type": "string"})
    # The token rides only on the managed export, never into the job-directory copies.
    managed_actions = [{"key": "Authorization", "value": token, "action": "upsert"}, *resource_actions]

    # Operations that exist only as spans (sandbox start/exec, model calls) still get latency and count series.
    # Exported remotely only: locally the same calls and durations are in `traces.jsonl`.
    span_metrics = {
        "histogram": {
            "explicit": {"buckets": ["250ms", "1s", "2s", "5s", "10s", "30s", "60s", "120s", "300s", "600s", "1800s"]}
        },
        "dimensions": [{"name": "service.name.override"}, {"name": "nemo.gym.sandbox.provider"}],
        "metrics_flush_interval": f"{obs.scrape_interval_seconds}s",
    }

    local_receivers = (["prometheus"] if scrape_configs else []) + ["otlp"]
    node_filter = _local_node_metrics_filter(config)
    local_filters = [NODE_METRICS_FILTER] if node_filter else []
    trace_transforms = ["transform/identity", *engine_transforms]
    doc = {
        "extensions": {"health_check": {"endpoint": f"0.0.0.0:{health_port}", **health_check}},
        "connectors": {"span_metrics": span_metrics},
        "receivers": {
            **({"prometheus": {"config": {"scrape_configs": scrape_configs}}} if scrape_configs else {}),
            "otlp": {
                "protocols": {
                    "grpc": {"endpoint": f"0.0.0.0:{grpc_port}"},
                    "http": {"endpoint": f"0.0.0.0:{http_port}"},
                }
            },
        },
        "processors": {
            "batch": {},
            "resource/managed": {"attributes": managed_actions},
            "resource/local": {"attributes": resource_actions},
            "transform/identity": identity,
            "transform/metric_names": rename_colon_metrics,
            **engine_transforms,
            **({NODE_METRICS_FILTER: node_filter} if node_filter else {}),
        },
        "exporters": {
            "otlp_http/managed": {"endpoint": obs.endpoint, "headers": {"Authorization": f"Bearer {token}"}},
            **{f"file/{signal}": {"path": f"{file_dir}/{signal}.jsonl"} for signal in COLLECTOR_FILE_SIGNALS},
        },
        "service": {
            "extensions": ["health_check"],
            # debug would print every batch, token included, into the collector log.
            # No self-metrics: they would open the collector's fixed default listener, localhost:8888.
            "telemetry": {"logs": {"level": "info"}, "metrics": {"level": "none"}},
            "pipelines": {
                "metrics": {
                    "receivers": [*local_receivers, "span_metrics"],
                    "processors": ["transform/metric_names", "transform/identity", "resource/managed", "batch"],
                    "exporters": ["otlp_http/managed"],
                },
                # Filtered before `resource/local` overwrites `service.name`, while it still names the scrape job.
                "metrics/local": {
                    "receivers": local_receivers,
                    "processors": [
                        "transform/metric_names",
                        "transform/identity",
                        *local_filters,
                        "resource/local",
                        "batch",
                    ],
                    "exporters": ["file/metrics"],
                },
                "traces": {
                    "receivers": ["otlp"],
                    "processors": [*trace_transforms, "resource/managed", "batch"],
                    "exporters": ["otlp_http/managed"],
                },
                "traces/local": {
                    "receivers": ["otlp"],
                    "processors": [*trace_transforms, "resource/local", "batch"],
                    "exporters": ["file/traces", "span_metrics"],
                },
                "logs": {
                    "receivers": ["otlp"],
                    "processors": ["transform/identity", "resource/managed", "batch"],
                    "exporters": ["otlp_http/managed"],
                },
                "logs/local": {
                    "receivers": ["otlp"],
                    "processors": ["transform/identity", "resource/local", "batch"],
                    "exporters": ["file/logs"],
                },
            },
        },
    }
    if not obs.remote_export:
        del doc["processors"]["resource/managed"]
        del doc["exporters"]["otlp_http/managed"]
        for signal in ("metrics", "traces", "logs"):
            del doc["service"]["pipelines"][signal]
        # Span metrics feed only the remote export; a connector nothing receives from fails collector startup.
        del doc["connectors"]
        doc["service"]["pipelines"]["traces/local"]["exporters"].remove("span_metrics")
    return yaml.safe_dump(doc, sort_keys=False)


NODE_METRICS_FILTER = "filter/local_node_metrics"
# The scrape job name, which the prometheus receiver sets as `service.name` on every node's series.
NODE_SCRAPE_JOB = "node"


def _ottl_string(value: str) -> str:
    """`value` as an OTTL string literal inside the collector's YAML: `$$` stops the collector's own `${...}` expansion."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$") + '"'


def _local_node_metrics_filter(config: SubmitConfig) -> dict | None:
    """The `filter` processor that drops node_exporter metrics outside `otel.local_node_metrics` from the local file.

    Keyed on the scrape job rather than a name prefix, so it covers every family node_exporter serves (including
    textfile collectors with their own prefixes) on every scraped node, and leaves DCGM, engine and Gym metrics alone.
    """
    obs = config.otel
    if obs.node_metrics_port is None or obs.local_node_metrics is None:
        return None
    keep = "^(?:" + "|".join(f"(?:{p})" for p in [*obs.local_node_metrics, *obs.local_node_metrics_extra]) + ")$"
    condition = (
        f'resource.attributes["service.name"] == {_ottl_string(NODE_SCRAPE_JOB)} '
        f"and not IsMatch(metric.name, {_ottl_string(keep)})"
    )
    return {"metrics": {"metric": [condition]}}
