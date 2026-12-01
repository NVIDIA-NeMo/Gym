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
"""Config fields `gym eval submit` still accepts but has replaced.

Each deprecation is a plain function on the raw config dict, run before the strict schema validates it, so the old
keys are gone by the time `extra="forbid"` looks. `SubmitConfig` calls `translate_deprecated` once. At the end of a
window an entry keeps its `applies` and its `rewrite` raises with the replacement; the entry is deleted later.
"""

from dataclasses import dataclass
from typing import Any, Callable


REMOVE_IN = "0.11.0"
MIGRATION_PAGE = "orchestration/migration"

_MODEL_SERVICE_TYPES = ("vllm", "vllm_pd")
_OLD_POLICY_FIELDS = ("policy_model", "policy_host", "policy_model_type")
_OLD_DEFAULT_POLICY_TYPE = "openai_model"


@dataclass(frozen=True)
class Deprecation:
    name: str
    remove_in: str
    applies: Callable[[dict[str, Any]], bool]
    # The new raw dict, and the message that shows the user the new form with their own values. The flag says the
    # dict is a saved config read back.
    rewrite: Callable[[dict[str, Any], bool], tuple[dict[str, Any], str]]


def _policy_fields_apply(raw: dict[str, Any]) -> bool:
    driver = raw.get("driver")
    return isinstance(driver, dict) and any(field in driver for field in _OLD_POLICY_FIELDS)


def _rewrite_policy_fields(raw: dict[str, Any], saved_config: bool) -> tuple[dict[str, Any], str]:
    driver = dict(raw["driver"])
    name = driver.pop("policy_model", None)
    host = driver.pop("policy_host", None)
    given_type = driver.pop("policy_model_type", None)
    model_type = _OLD_DEFAULT_POLICY_TYPE if given_type is None else given_type
    raw = {**raw, "driver": driver}
    benchmarks = driver.get("benchmarks")
    if not isinstance(benchmarks, dict):
        return raw, ""

    services = raw.get("services") if isinstance(raw.get("services"), dict) else {}
    model_services = [
        service_name
        for service_name, service in services.items()
        if isinstance(service, dict) and service.get("type") in _MODEL_SERVICE_TYPES
    ]
    benchmarks = {key: dict(bench) if isinstance(bench, dict) else bench for key, bench in benchmarks.items()}
    driver["benchmarks"] = benchmarks
    translated = False
    for bench_name, bench in benchmarks.items():
        if not isinstance(bench, dict):
            continue
        run = dict(bench.get("run") or {})
        if model_type == "":
            if bench.get("command") is None and "policy_model" not in run:
                run["policy_model"] = {}
                translated = True
        elif name is not None:
            if bench.get("command") is not None:
                if saved_config:
                    # The saved run already holds the policy keys the old config wrote for the command to read.
                    bench["policy_service"], bench["policy_model_type"] = name, model_type
                elif len(model_services) > 1:
                    raise ValueError(
                        f"Benchmark '{bench_name}' runs a `command` and services has several model services "
                        f"({', '.join(model_services)}); `driver.policy_model: {name}` used to choose its policy, "
                        "and a `command` benchmark has no `run` to hold a reference. Keep one model service in "
                        "`services`, or run the benchmark through `gym eval run`."
                    )
                continue
            if "policy_model" in run:
                raise ValueError(
                    f"Benchmark '{bench_name}' run config sets `policy_model` but `driver.policy_model` is also set "
                    f"('{name}'). Remove `driver.policy_model`, `policy_host` and `policy_model_type`."
                )
            run["policy_model"] = {"responses_api_models": {model_type: f"service:{name}"}}
            translated = True
        if run or "run" in bench:
            bench["run"] = run

    lines = [
        f"`driver.policy_model`, `policy_host` and `policy_model_type` are deprecated and will be removed in "
        f"{REMOVE_IN} (migration: {MIGRATION_PAGE})."
    ]
    if translated and name is not None and model_type != "":
        lines.append(
            "Write this in each benchmark's `run` instead:\n"
            f"  policy_model:\n    responses_api_models:\n      {model_type}: service:{name}"
        )
    elif translated:
        lines.append('`policy_model_type: ""` became `run.policy_model: {}` in each benchmark.')
    if host not in (None, "localhost"):
        lines.append(
            f"`policy_host: {host}` is ignored: the policy is addressed by its `service:` reference. For an address "
            "callers outside the job can route to, set the policy server's URL field in `run.policy_model` yourself."
        )
    return raw, "\n".join(lines)


POLICY_FIELDS = Deprecation(
    name="policy_fields",
    remove_in=REMOVE_IN,
    applies=_policy_fields_apply,
    rewrite=_rewrite_policy_fields,
)


def _server_per_node_apply(raw: dict[str, Any]) -> bool:
    services = raw.get("services")
    return isinstance(services, dict) and any(
        isinstance(service, dict) and "server_per_node" in service for service in services.values()
    )


def _pool_nodes(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    compute = raw.get("compute")
    pools = next(iter(compute.values()), {}).get("node_pools") if isinstance(compute, dict) and compute else None
    return pools if isinstance(pools, dict) else {}


def _rewrite_server_per_node(raw: dict[str, Any], saved_config: bool) -> tuple[dict[str, Any], str]:
    """`server_per_node: true` on a vllm service or a vllm_pd service becomes a `route` with one copy per node of the
    pool: `{copies: <nodes of the pool>, front: none}`, on the service or on each tier."""
    pools = _pool_nodes(raw)
    services = {
        name: dict(service) if isinstance(service, dict) else service for name, service in raw["services"].items()
    }
    shown: list[str] = []
    unfilled: list[str] = []

    def route_of(label: str, service: dict[str, Any]) -> dict[str, Any]:
        if "route" in service:
            raise ValueError(f"{label} sets both `server_per_node` and `route`. Remove `server_per_node`.")
        pool = service.get("node_pool")
        if pool not in pools:
            raise ValueError(
                f"{label} sets `server_per_node` but its node_pool ({pool!r}) is not one of the compute's node pools. "
                "Write `route: {copies: <number of servers>, front: none}` instead."
            )
        copies = int(pools[pool].get("nodes", 1))
        gpus_per_node = pools[pool].get("gpus_per_node")
        size = int(service.get("tensor_parallel_size", 1)) * int(service.get("pipeline_parallel_size", 1))
        if gpus_per_node is not None and size < int(gpus_per_node):
            unfilled.append(label)
        shown.append(f"{label}: route: {{copies: {copies}, front: none}}")
        return {**service, "route": {"copies": copies, "front": "none"}}

    for name, service in services.items():
        if not isinstance(service, dict) or "server_per_node" not in service:
            continue
        per_node = service.pop("server_per_node")
        if service.get("type") == "vllm_pd":
            if per_node:
                for tier in ("prefill", "decode"):
                    if isinstance(service.get(tier), dict):
                        service[tier] = route_of(f"{name}.{tier}", service[tier])
        elif per_node:
            services[name] = route_of(name, service)
    lines = [
        f"`server_per_node` is deprecated and will be removed in {REMOVE_IN} (migration: {MIGRATION_PAGE}). "
        "It is treated as:"
    ]
    lines += [f"  {line}" for line in shown] or ["  (nothing: it was false)"]
    if unfilled:
        lines.append(
            f"The planner places copies, so {', '.join(unfilled)} may share a node with other copies when a server "
            "does not fill its node; `server_per_node` put exactly one on each node."
        )
    return {**raw, "services": services}, "\n".join(lines)


SERVER_PER_NODE = Deprecation(
    name="server_per_node",
    remove_in=REMOVE_IN,
    applies=_server_per_node_apply,
    rewrite=_rewrite_server_per_node,
)


def _otel_traces_apply(raw: dict[str, Any]) -> bool:
    otel = raw.get("otel")
    return isinstance(otel, dict) and "vllm_traces" in otel


def _rewrite_otel_traces(raw: dict[str, Any], saved_config: bool) -> tuple[dict[str, Any], str]:
    """`otel.vllm_traces` is the plain `otel.traces` switch: every service that can trace does."""
    otel = dict(raw["otel"])
    value = otel.pop("vllm_traces")
    if "traces" in otel:
        raise ValueError("`otel` sets both `vllm_traces` and `traces`. Remove `vllm_traces`.")
    otel["traces"] = value
    return {**raw, "otel": otel}, (
        f"`otel.vllm_traces` is deprecated and will be removed in {REMOVE_IN} (migration: {MIGRATION_PAGE}). "
        f"It is treated as `otel.traces: {str(value).lower()}`."
    )


OTEL_TRACES = Deprecation(
    name="otel_vllm_traces",
    remove_in=REMOVE_IN,
    applies=_otel_traces_apply,
    rewrite=_rewrite_otel_traces,
)

DEPRECATIONS = [POLICY_FIELDS, SERVER_PER_NODE, OTEL_TRACES]


def translate_deprecated(raw: dict[str, Any], *, saved_config: bool = False) -> tuple[dict[str, Any], list[str]]:
    """`raw` with every deprecated field rewritten, and one notice per deprecation that applied.

    `raw` is not modified. `saved_config` says the dict is a saved config read back: a rewrite that would reject a
    config the user can fix keeps what the saved run already holds instead, and the caller reports at info level.
    """
    notices: list[str] = []
    for deprecation in DEPRECATIONS:
        if deprecation.applies(raw):
            raw, notice = deprecation.rewrite(raw, saved_config)
            notices.append(notice)
    return raw, notices
