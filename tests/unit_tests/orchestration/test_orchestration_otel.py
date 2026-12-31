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

import contextlib
import glob
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from nemo_gym.orchestration.api import LOCAL_NODE_METRICS, SubmitConfig
from nemo_gym.orchestration.executors import otel as obs_module
from nemo_gym.orchestration.executors.connection import LocalConnection
from nemo_gym.orchestration.executors.otel import (
    FIXED_COLLECTOR_PORTS,
    NODE_METRICS_FILTER,
    collector_config_path,
    otel_active,
    render_collector_config,
    resolve_token,
    scrape_targets,
)
from nemo_gym.orchestration.executors.slurm import SlurmExecutor
from nemo_gym.orchestration.executors.slurm import chain as slurm_chain
from nemo_gym.orchestration.executors.slurm import executor as slurm_executor
from nemo_gym.orchestration.executors.slurm import judge_job as slurm_judge_job
from nemo_gym.orchestration.executors.slurm import script as slurm_script
from nemo_gym.orchestration.executors.slurm.resume_script import render_resume_epilogue
from nemo_gym.orchestration.executors.slurm.script import (
    _collector_command,
    _collector_reserved_ports,
    build_sbatch_script,
)
from nemo_gym.orchestration.jobs import RESOLVED_CONFIG_NAME


BENCH_DIR = Path("/remote/jobs/gym-job-20260921T100000Z-abc123/scicode")


def _config(**overrides):
    base = {
        "services": {"policy": {"type": "vllm", "container": "vllm:latest", "model": "/checkpoint", "port": 8000}},
        "compute": {"cluster-a": {"type": "slurm", "account": "acct", "hostname": None}},
        "driver": {"container": "gym:latest", "policy_model": "policy", "benchmarks": {"scicode": {}}},
        "job": {"output_path": "/remote/jobs"},
        "otel": {"endpoint": "https://otlp.example.com", "service_name": "my-registered-service"},
    }
    if "otel" in overrides:
        overrides = {**overrides, "otel": {**base["otel"], **overrides["otel"]}}
    return SubmitConfig.model_validate({**base, **overrides})


def _sync_extras(script: str) -> str:
    """The extras the driver install requests of uv; the checkout's pyproject.toml decides which of them it keeps."""
    match = re.search(r'_gym_sync_extras="\$\(_gym_declared_extras((?: --extra [\w-]+)+)\)"', script)
    assert match, "the driver install requests no extras"
    return match.group(1)


def _script(config, bench_dir=BENCH_DIR):
    compute = next(iter(config.compute.values()))
    return build_sbatch_script(config, "scicode", config.driver.benchmarks["scicode"], compute, bench_dir)


@pytest.fixture(autouse=True)
def _fixed_user(monkeypatch):
    monkeypatch.setattr(obs_module.getpass, "getuser", lambda: "someone")


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------


def test_otel_is_on_by_default():
    assert _config().otel.enabled is True
    assert _config().otel.remote_export is True


def test_otel_can_be_disabled():
    assert _config(otel={"enabled": False}).otel.enabled is False


def test_otel_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        _config(otel={"enabld": False})


def test_otel_rejects_invalid_token_env_name():
    with pytest.raises(ValidationError, match="token_env"):
        _config(otel={"token_env": "not a var"})


def test_otel_is_part_of_the_resolved_config():
    dumped = _config().model_dump(mode="json")
    assert dumped["otel"]["service_name"] == "my-registered-service"
    assert dumped["otel"]["token_env"] == "OTEL_TOKEN"


def test_otel_has_no_destination_by_default():
    bare = SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"c": {"type": "slurm", "account": "a"}},
            "driver": {"container": "gym:latest", "benchmarks": {"b": {}}},
            "job": {"output_path": "/remote"},
        }
    )
    assert bare.otel.enabled is True
    assert bare.otel.endpoint is None
    assert bare.otel.service_name is None


# ---------------------------------------------------------------------------
# activation + token
# ---------------------------------------------------------------------------


def test_scrape_targets_are_the_model_services():
    config = _config(
        services={
            "policy": {"type": "vllm", "container": "vllm:latest", "model": "m", "port": 8000},
            "judge": {"type": "vllm", "container": "vllm:latest", "model": "j", "port": 8100},
            "head": {"type": "ray", "container": "ray:latest"},
        }
    )
    assert scrape_targets(config) == {"policy": 8000, "judge": 8100}


def test_scrape_targets_include_both_tiers_of_a_pd_service():
    pd = {
        "type": "vllm_pd",
        "container": "vllm:latest",
        "model": "m",
        "prefill": {"node_pool": "prefill"},
        "decode": {"node_pool": "decode"},
    }
    pools = {"prefill": {"partition": "batch"}, "decode": {"partition": "batch"}}
    config = _config(
        services={"policy": pd},
        compute={"cluster-a": {"type": "slurm", "account": "acct", "node_pools": pools}},
    )
    assert scrape_targets(config) == {"policy-prefill": 8001, "policy-decode": 8002, "policy": 8000}


def test_cpu_pool_disables_dcgm_but_keeps_requested_groups():
    cpu = {"partition": "cpu", "gpus_per_node": 0}
    config = _config(
        compute={"cluster": {"type": "slurm", "account": "acct", "node_pools": {"cpu": cpu}}},
        services={"head": {"type": "ray", "container": "ray:latest"}},
        driver={"benchmarks": {"scicode": {}}},
        otel={"remote_export": False, "gym_span_groups": "default", "vllm_traces": True},
    )
    assert not config.otel.vllm_traces
    assert config.otel.gpu_metrics_port is None
    assert config.otel.gym_span_groups == "default"


def test_hosted_diagnostics_only_writes_local_files(monkeypatch):
    monkeypatch.delenv("OTEL_TOKEN", raising=False)
    config = _config(
        services={}, driver={"benchmarks": {"scicode": {}}}, otel={"remote_export": False, "vllm_traces": True}
    )
    assert config.otel.gym_span_groups == "default,per_rollout,sandbox"
    assert config.otel.gpu_metrics_port is None
    assert not config.otel.vllm_traces
    assert resolve_token(config) is None
    doc = _rendered(config)
    assert doc["exporters"]["file/traces"]["path"].endswith("/traces.jsonl")
    assert not any("managed" in key for key in doc["exporters"])


def test_active_without_a_model_service():
    """Gym's own servers produce telemetry with or without a local model, so the collector runs."""
    driver = {"container": "gym:latest", "benchmarks": {"scicode": {}}}
    assert otel_active(_config(services={}, driver=driver))
    assert otel_active(_config(services={"head": {"type": "ray", "container": "ray:latest"}}, driver=driver))


def test_collector_without_scrape_targets_has_no_prometheus_receiver():
    driver = {"container": "gym:latest", "benchmarks": {"scicode": {}}}
    doc = _rendered(_config(services={}, driver=driver, otel={"gpu_metrics_port": None, "node_metrics_port": None}))
    assert "prometheus" not in doc["receivers"]
    assert doc["service"]["pipelines"]["metrics"]["receivers"] == ["otlp", "span_metrics"]
    # The node exporter alone justifies the receiver for a hosted job.
    doc = _rendered(_config(services={}, driver=driver))
    assert [s["job_name"] for s in doc["receivers"]["prometheus"]["config"]["scrape_configs"]] == ["node"]
    assert doc["service"]["pipelines"]["metrics"]["receivers"] == ["prometheus", "otlp", "span_metrics"]


def test_inactive_when_disabled():
    assert not otel_active(_config(otel={"enabled": False}))


def test_resolve_token_reads_the_submitting_env(monkeypatch):
    monkeypatch.setenv("OTEL_TOKEN", "secret-token")
    assert resolve_token(_config()) == "secret-token"


def test_resolve_token_honours_token_env(monkeypatch):
    monkeypatch.delenv("OTEL_TOKEN", raising=False)
    monkeypatch.setenv("MY_TOKEN", "other")
    assert resolve_token(_config(otel={"token_env": "MY_TOKEN"})) == "other"


@pytest.mark.parametrize("token", [None, ""])
def test_missing_token_disables_remote_export_with_a_warning(monkeypatch, caplog, token):
    monkeypatch.delenv("NVAUTH_TOKEN", raising=False)
    if token is not None:
        monkeypatch.setenv("NVAUTH_TOKEN", token)
    config = _config(otel={"token_env": "NVAUTH_TOKEN"})

    assert resolve_token(config) is None
    assert config.otel.enabled is True
    assert config.otel.remote_export is False
    assert "NVAUTH_TOKEN" in caplog.text
    assert "otel.remote_export=false" in caplog.text
    assert "otel/" in caplog.text
    resolve_token(config)
    assert len(caplog.records) == 1


@pytest.mark.parametrize("otel", [{"enabled": False}, {"remote_export": False}])
def test_disabled_remote_export_does_not_resolve_a_token(monkeypatch, caplog, otel):
    monkeypatch.setenv("OTEL_TOKEN", "unused-secret")
    assert resolve_token(_config(otel=otel)) is None
    assert not caplog.records


# ---------------------------------------------------------------------------
# collector config
# ---------------------------------------------------------------------------


def _rendered(config=None):
    return yaml.safe_load(render_collector_config(config or _config(), "scicode", BENCH_DIR))


def _attrs(doc, processor="resource/managed"):
    return {a["key"]: (a["value"], a["action"]) for a in doc["processors"][processor]["attributes"] if "value" in a}


def test_collector_converts_the_slurm_job_id_to_a_string():
    actions = _rendered()["processors"]["resource/local"]["attributes"]
    convert = [a for a in actions if a["action"] == "convert"]
    assert convert == [{"key": "slurm_job_id", "action": "convert", "converted_type": "string"}]
    assert actions.index(convert[0]) > max(
        i for i, a in enumerate(actions) if a["key"] == "slurm_job_id" and "value" in a
    )


def test_collector_scrapes_the_node_exporters_by_default_and_can_skip_them():
    by_job = {s["job_name"]: s for s in _rendered()["receivers"]["prometheus"]["config"]["scrape_configs"]}
    assert by_job["dcgm"]["static_configs"][0]["targets"] == ["localhost:9400"]
    assert by_job["node"]["static_configs"][0]["targets"] == ["localhost:9100"]
    assert by_job["dcgm"]["scrape_interval"] == "15s"

    off = _config(otel={"gpu_metrics_port": None, "node_metrics_port": 9200})
    jobs = {s["job_name"]: s for s in _rendered(off)["receivers"]["prometheus"]["config"]["scrape_configs"]}
    assert "dcgm" not in jobs
    assert jobs["node"]["static_configs"][0]["targets"] == ["localhost:9200"]


def test_collector_scrapes_every_model_service_on_localhost():
    config = _config(
        services={
            "policy": {"type": "vllm", "container": "vllm:latest", "model": "m", "port": 8000},
            "judge": {"type": "vllm", "container": "vllm:latest", "model": "j", "port": 8100},
        }
    )
    scrapes = _rendered(config)["receivers"]["prometheus"]["config"]["scrape_configs"]
    by_job = {s["job_name"]: s for s in scrapes}
    assert by_job["gym-vllm/policy"]["static_configs"][0]["targets"] == ["localhost:8000"]
    assert by_job["gym-vllm/judge"]["static_configs"][0]["targets"] == ["localhost:8100"]
    assert by_job["gym-vllm/policy"]["static_configs"][0]["labels"] == {"gym_service": "policy"}
    assert by_job["gym-vllm/policy"]["scrape_interval"] == "15s"


def test_scraped_engine_display_name_is_component_slash_service():
    """The scrape job name becomes the engine's `service.name.override`; the docs promise this shape."""
    jobs = {s["job_name"] for s in _rendered()["receivers"]["prometheus"]["config"]["scrape_configs"]}
    assert "gym-vllm/policy" in jobs
    custom = _rendered(_config(otel={"component": "engine"}))
    assert "engine/policy" in {s["job_name"] for s in custom["receivers"]["prometheus"]["config"]["scrape_configs"]}


def test_collector_keeps_each_producers_own_name_as_display_identity():
    doc = _rendered()
    identity = doc["processors"]["transform/identity"]
    rule = (
        'set(resource.attributes["service.name.override"], resource.attributes["service.name"]) '
        'where resource.attributes["service.name.override"] == nil and resource.attributes["service.name"] != nil'
    )
    for signal in ("metric", "trace", "log"):
        assert identity[f"{signal}_statements"] == [{"context": "resource", "statements": [rule]}]
    for name, pipeline in doc["service"]["pipelines"].items():
        processors = pipeline["processors"]
        resource = "resource/local" if name.endswith("/local") else "resource/managed"
        assert processors.index("transform/identity") < processors.index(resource), name
    assert "service.name.override" not in _attrs(doc)


def test_collector_metrics_pipeline_also_accepts_otlp_metrics():
    pipelines = _rendered()["service"]["pipelines"]
    assert pipelines["metrics"]["receivers"] == ["prometheus", "otlp", "span_metrics"]
    assert pipelines["metrics/local"]["receivers"] == ["prometheus", "otlp"]


def test_collector_derives_metrics_from_spans_with_display_identity_and_sandbox_provider():
    doc = _rendered()
    connector = doc["connectors"]["span_metrics"]
    assert connector["dimensions"] == [{"name": "service.name.override"}, {"name": "nemo.gym.sandbox.provider"}]
    assert connector["metrics_flush_interval"] == "15s"
    assert "span_metrics" in doc["service"]["pipelines"]["traces/local"]["exporters"]
    assert "span_metrics" not in doc["service"]["pipelines"]["traces"]["exporters"]
    traces = doc["service"]["pipelines"]["traces/local"]["processors"]
    assert traces.index("transform/identity") < traces.index("resource/local")
    # Remote only: the local traces file already holds every span the series are derived from.
    assert "span_metrics" in doc["service"]["pipelines"]["metrics"]["receivers"]
    assert "span_metrics" not in doc["service"]["pipelines"]["metrics/local"]["receivers"]


def _node_filter(doc):
    return doc["processors"].get(NODE_METRICS_FILTER)


def _kept_by_local_filter(doc, metric_name, service_name="node"):
    """Evaluates the rendered filter condition the way the collector does, for the two terms it is built from."""
    (condition,) = _node_filter(doc)["metrics"]["metric"]
    match = re.fullmatch(
        r'resource\.attributes\["service\.name"\] == "(?P<job>[^"]+)" and not IsMatch\(metric\.name, "(?P<keep>.*)"\)',
        condition,
    )
    assert match, condition
    # Undo the collector's `$$` escape; the default patterns carry no OTTL string escapes.
    keep = match["keep"].replace("$$", "$")
    dropped = service_name == match["job"] and re.search(keep, metric_name) is None
    return not dropped


def test_local_metrics_keep_a_short_list_of_node_exporter_metrics():
    doc = _rendered()
    pipelines = doc["service"]["pipelines"]
    local = pipelines["metrics/local"]["processors"]
    # Applied while `service.name` still names the scrape job, before resource/local overwrites it.
    assert local.index("transform/identity") < local.index(NODE_METRICS_FILTER) < local.index("resource/local")
    for kept in (
        "up",
        "node_cpu_seconds_total",
        "node_load1",
        "node_load15",
        "node_memory_MemAvailable_bytes",
        "node_pressure_cpu_waiting_seconds_total",
        "node_network_receive_bytes_total",
        "node_infiniband_port_data_transmitted_bytes_total",
    ):
        assert _kept_by_local_filter(doc, kept), kept
    for dropped in (
        "node_systemd_unit_state",
        "node_cpu_scaling_governor",
        "node_load1_extra",
        "node_infiniband_port_errors_received_total",
        "ib_vport_rx_write_requests",
        "node_mountstats_nfs_read_bytes_total",
    ):
        assert not _kept_by_local_filter(doc, dropped), dropped
    # Other producers are never filtered, whatever the metric is called.
    for service in ("dcgm", "gym-vllm/policy", "nemo-gym/policy_model"):
        assert _kept_by_local_filter(doc, "node_systemd_unit_state", service), service


def test_remote_metrics_are_not_filtered():
    doc = _rendered()
    assert NODE_METRICS_FILTER not in doc["service"]["pipelines"]["metrics"]["processors"]
    assert doc["service"]["pipelines"]["metrics"]["processors"] == [
        "transform/metric_names",
        "transform/identity",
        "resource/managed",
        "batch",
    ]


def test_local_node_metrics_null_keeps_everything_locally():
    doc = _rendered(_config(otel={"local_node_metrics": None}))
    assert NODE_METRICS_FILTER not in doc["processors"]
    assert NODE_METRICS_FILTER not in doc["service"]["pipelines"]["metrics/local"]["processors"]


def test_local_node_metrics_extra_extends_the_default_list():
    config = _config(otel={"local_node_metrics_extra": ["node_disk_.*", "ib_vport_rx_.*"]})
    assert config.otel.local_node_metrics == list(LOCAL_NODE_METRICS)
    doc = _rendered(config)
    for kept in ("node_disk_read_bytes_total", "ib_vport_rx_write_requests", "node_cpu_seconds_total"):
        assert _kept_by_local_filter(doc, kept), kept
    assert not _kept_by_local_filter(doc, "node_systemd_unit_state")


def test_local_node_metrics_can_be_replaced():
    doc = _rendered(_config(otel={"local_node_metrics": ["node_load1"]}))
    assert _kept_by_local_filter(doc, "node_load1")
    assert not _kept_by_local_filter(doc, "node_cpu_seconds_total")


def test_no_node_filter_without_a_node_scrape():
    doc = _rendered(_config(otel={"node_metrics_port": None}))
    assert NODE_METRICS_FILTER not in doc["processors"]


def test_local_node_metrics_rejects_an_invalid_pattern():
    with pytest.raises(ValidationError, match="not a valid regular expression"):
        _config(otel={"local_node_metrics_extra": ["node_(cpu"]})


def test_local_node_metrics_filter_escapes_the_collectors_expansion():
    (condition,) = _rendered(_config(otel={"local_node_metrics": ['a"b\\d$']}))["processors"][NODE_METRICS_FILTER][
        "metrics"
    ]["metric"]
    assert 'IsMatch(metric.name, "^(?:(?:a\\"b\\\\d$$))$$")' in condition


def test_collector_renames_colon_metrics_to_underscores_before_export():
    doc = _rendered()
    statements = doc["processors"]["transform/metric_names"]["metric_statements"]
    assert statements == [
        {"context": "metric", "statements": ['replace_pattern(metric.name, "^([^:]+):(.+)$", "$${1}_$${2}")']}
    ]
    assert doc["service"]["pipelines"]["metrics"]["processors"][0] == "transform/metric_names"


def test_collector_stamps_the_dashboard_labels():
    attrs = _attrs(_rendered())
    assert attrs["user"] == ("someone", "upsert")
    assert attrs["run_id"] == ("gym-job-20260921T100000Z-abc123", "upsert")
    assert attrs["slurm_job_id"] == ("${env:SLURM_JOB_ID}", "upsert")
    assert attrs["benchmark"] == ("scicode", "upsert")
    assert attrs["cluster"] == ("cluster-a", "upsert")
    assert attrs["model"] == ("/checkpoint", "upsert")


def test_collector_model_label_prefers_served_model_name():
    config = _config(
        services={
            "policy": {
                "type": "vllm",
                "container": "vllm:latest",
                "model": "/checkpoint",
                "served_model_name": "super-bf16",
            }
        }
    )
    assert _attrs(_rendered(config))["model"][0] == "super-bf16"


def test_collector_omits_model_label_without_a_policy_model():
    config = _config(driver={"container": "gym:latest", "benchmarks": {"scicode": {}}})
    assert "model" not in _attrs(_rendered(config))


def test_collector_routes_via_service_name_and_token_attribute():
    doc = _rendered()
    attrs = _attrs(doc)
    assert attrs["service.name"] == ("my-registered-service", "upsert")
    assert attrs["Authorization"] == ("${env:OTEL_TOKEN}", "upsert")
    exporter = doc["exporters"]["otlp_http/managed"]
    assert exporter["endpoint"] == "https://otlp.example.com"
    assert exporter["headers"]["Authorization"] == "Bearer ${env:OTEL_TOKEN}"


def test_collector_token_reference_follows_token_env():
    doc = _rendered(_config(otel={"token_env": "MY_TOKEN"}))
    assert _attrs(doc)["Authorization"][0] == "${env:MY_TOKEN}"
    assert doc["exporters"]["otlp_http/managed"]["headers"]["Authorization"] == "Bearer ${env:MY_TOKEN}"


def test_collector_writes_a_local_copy_next_to_the_managed_export():
    doc = _rendered()
    # Node-local while the job runs; the collector's step appends it into the job directory when it stops.
    assert doc["exporters"]["file/metrics"]["path"] == "${env:GYM_OTEL_LOCAL_DIR}/metrics.jsonl"
    for signal in ("metrics", "traces", "logs"):
        managed, local = doc["service"]["pipelines"][signal], doc["service"]["pipelines"][f"{signal}/local"]
        assert managed["exporters"] == ["otlp_http/managed"]
        assert local["exporters"][0] == f"file/{signal}"
        # The local copy receives everything the managed export does, except the remote-only span metrics.
        assert [r for r in managed["receivers"] if r != "span_metrics"] == local["receivers"]


def test_local_only_collector_needs_no_destination_or_token():
    config = _config(otel={"remote_export": False, "endpoint": None, "service_name": None})
    doc = _rendered(config)

    assert set(doc["exporters"]) == {"file/metrics", "file/traces", "file/logs"}
    assert set(doc["service"]["pipelines"]) == {"metrics/local", "traces/local", "logs/local"}
    # With no remote metrics pipeline to receive them, span metrics are not derived at all.
    assert "connectors" not in doc
    assert "span_metrics" not in doc["service"]["pipelines"]["traces/local"]["exporters"]
    assert "service.name" not in _attrs(doc, "resource/local")
    for signal in ("metrics", "traces", "logs"):
        local = doc["service"]["pipelines"][f"{signal}/local"]
        assert f"file/{signal}" in local["exporters"]
        assert doc["exporters"][f"file/{signal}"]["path"] == f"${{env:GYM_OTEL_LOCAL_DIR}}/{signal}.jsonl"
    rendered = yaml.safe_dump(doc)
    assert "OTEL_TOKEN" not in rendered
    assert "Authorization" not in rendered
    assert "managed" not in rendered


def test_collector_for_a_job_script_without_the_copy_writes_into_the_job_directory():
    doc = yaml.safe_load(render_collector_config(_config(), "scicode", BENCH_DIR, node_local=False))
    for signal in ("metrics", "traces", "logs"):
        assert doc["exporters"][f"file/{signal}"]["path"] == str(BENCH_DIR / "otel" / f"{signal}.jsonl")


def test_the_token_never_reaches_the_job_directory_copies():
    doc = _rendered()
    assert "Authorization" in _attrs(doc, "resource/managed")
    assert "Authorization" not in _attrs(doc, "resource/local")
    local_keys = {a["key"] for a in doc["processors"]["resource/local"]["attributes"]}
    assert local_keys == {a["key"] for a in doc["processors"]["resource/managed"]["attributes"]} - {"Authorization"}
    for name, pipeline in doc["service"]["pipelines"].items():
        writes_files = any(e.startswith("file/") for e in pipeline["exporters"])
        assert writes_files == ("resource/local" in pipeline["processors"]), name
        assert writes_files == name.endswith("/local"), name
        assert ("otlp_http/managed" in pipeline["exporters"]) == ("resource/managed" in pipeline["processors"]), name


def test_collector_log_level_does_not_print_batches():
    assert _rendered()["service"]["telemetry"]["logs"]["level"] == "info"


def test_collector_receives_otlp_on_the_ports_the_job_picked():
    protocols = _rendered()["receivers"]["otlp"]["protocols"]
    assert protocols["grpc"]["endpoint"] == "0.0.0.0:${env:GYM_OTEL_GRPC_PORT}"
    assert protocols["http"]["endpoint"] == "0.0.0.0:${env:GYM_OTEL_HTTP_PORT}"


def test_collector_exposes_a_health_check_on_the_job_port_that_names_the_job():
    doc = _rendered()
    assert doc["extensions"]["health_check"]["endpoint"] == "0.0.0.0:${env:GYM_OTEL_HEALTH_PORT}"
    # job.sh takes the collector on these ports for its own only when it answers with the job's id.
    assert doc["extensions"]["health_check"]["response_body"] == {
        "healthy": "Gym telemetry collector of Slurm job ${env:SLURM_JOB_ID}"
    }
    assert doc["service"]["extensions"] == ["health_check"]


def test_collector_opens_no_self_metrics_listener():
    # otelcol's own metrics default to a fixed localhost:8888 listener, which a second job on the node cannot bind.
    assert _rendered()["service"]["telemetry"]["metrics"] == {"level": "none"}


def test_collector_config_for_a_job_sh_without_job_ports_keeps_the_fixed_ports():
    doc = yaml.safe_load(render_collector_config(_config(), "scicode", BENCH_DIR, job_ports=False))
    grpc, http, health = FIXED_COLLECTOR_PORTS
    assert doc["receivers"]["otlp"]["protocols"]["grpc"]["endpoint"] == f"0.0.0.0:{grpc}"
    assert doc["receivers"]["otlp"]["protocols"]["http"]["endpoint"] == f"0.0.0.0:{http}"
    assert doc["extensions"]["health_check"] == {"endpoint": f"0.0.0.0:{health}"}


def test_collector_config_never_contains_the_token_value(monkeypatch):
    monkeypatch.setenv("OTEL_TOKEN", "secret-token")
    assert "secret-token" not in render_collector_config(_config(), "scicode", BENCH_DIR)


# ---------------------------------------------------------------------------
# sbatch script
# ---------------------------------------------------------------------------


def test_script_starts_the_collector_before_the_model_service():
    script = _script(_config())
    assert script.index("# service: otel_collector") < script.index("# service: policy")


def _collector_line(script):
    return next(
        line.strip() for line in script.splitlines() if "--output=logs/otel_collector-$SLURM_JOB_ID.log" in line
    )


def test_script_pins_the_collector_to_one_node_of_a_multi_node_job():
    """srun without node flags fans a step out to every node of the allocation; the collector must
    run once, on the batch host, where the vLLM head and the driver are."""
    multi = _config(
        compute={
            "cluster-a": {
                "type": "slurm",
                "account": "acct",
                "hostname": None,
                "node_pools": {"gpu": {"partition": "p", "nodes": 2, "ntasks_per_node": 1, "gpus_per_node": 8}},
            }
        }
    )
    line = _collector_line(_script(multi))
    assert " --nodes=1 --ntasks=1" in line
    # Named, not left to Slurm: the same node the driver is placed on.
    assert '--nodelist="${gym_nodes[0]}"' in line
    assert " --nodes=1 --ntasks=1" not in _collector_line(_script(_config()))


def test_script_runs_the_collector_on_the_node_by_default():
    line = _collector_line(_script(_config()))
    assert "--container" not in line
    assert line.startswith("env ")
    assert " srun --overlap --account=acct --output=logs/otel_collector-$SLURM_JOB_ID.log sh -c " in line
    # A node-local copy of the binary runs, with its jsonl written beside it.
    assert "src=$(command -v otelcol-contrib)" in line
    assert 'dir=$(mktemp -d "/tmp/gym-otel-$SLURM_JOB_ID.XXXXXX") && cp "$src" "$dir"/otelcol-contrib' in line
    assert 'export GYM_OTEL_LOCAL_DIR="$dir"' in line
    assert f'"$dir"/otelcol-contrib --config {collector_config_path(BENCH_DIR)} & pid=$!' in line
    assert line.rstrip().endswith("&")


def test_script_appends_the_node_local_jsonl_into_the_job_directory_once_the_collector_stops():
    line = _collector_line(_script(_config()))
    copy = f'cat "$dir/$s.jsonl" >> {BENCH_DIR / "otel"}/"$s.jsonl" && rm -f "$dir/$s.jsonl"'
    assert f'for s in metrics traces logs; do if [ -e "$dir/$s.jsonl" ]; then {copy}; fi; done' in line
    assert line.index("wait $pid") < line.index('trap "" TERM INT') < line.index(copy)
    assert line.rstrip(" &'").endswith("exit $rc")


def _run_collector_step(config, bench_dir, job_id, *, stop):
    """Run the collector step's own command as srun would, then `stop` it; returns its exit code and leftovers."""
    local_dirs = f"/tmp/gym-otel-{job_id}.*"
    step = subprocess.Popen(
        shlex.split(_collector_command(config, bench_dir)), env={**os.environ, "SLURM_JOB_ID": job_id}
    )
    try:
        deadline = time.monotonic() + 10
        while not glob.glob(f"{local_dirs}/traces.jsonl") and time.monotonic() < deadline:
            time.sleep(0.05)
        stop(step)
        return step.wait(timeout=10), glob.glob(local_dirs)
    finally:
        step.kill()
        for leftover in glob.glob(local_dirs):
            shutil.rmtree(leftover, ignore_errors=True)


def _fake_collector(tmp_path):
    """Writes one span node-local at start and one more when TERM asks it to flush, like the collector's exporter."""
    fake = tmp_path / "bin" / "otelcol-contrib"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/sh\n"
        'echo start >> "$GYM_OTEL_LOCAL_DIR/traces.jsonl"\n'
        "trap 'echo flushed >> \"$GYM_OTEL_LOCAL_DIR/traces.jsonl\"; exit 0' TERM\n"
        "while :; do sleep 0.05; done\n"
    )
    fake.chmod(0o755)
    return fake


@pytest.mark.skipif(shutil.which("sh") is None or shutil.which("mktemp") is None, reason="sh and mktemp needed")
def test_collector_step_appends_after_an_earlier_segment_when_slurm_terms_the_step(tmp_path):
    # At the time limit Slurm sends TERM to every process of the step: the shell passes it on, waits, then copies.
    bench_dir = tmp_path / "gym-job-x" / "scicode"
    (bench_dir / "otel").mkdir(parents=True)
    (bench_dir / "otel" / "traces.jsonl").write_text("earlier segment\n")
    config = _config(otel={"binary": str(_fake_collector(tmp_path))})

    rc, leftovers = _run_collector_step(config, bench_dir, f"t{os.getpid()}", stop=lambda p: p.send_signal(15))

    assert rc == 0
    assert (bench_dir / "otel" / "traces.jsonl").read_text() == "earlier segment\nstart\nflushed\n"
    assert not (bench_dir / "otel" / "metrics.jsonl").exists()
    assert leftovers == []


@pytest.mark.skipif(shutil.which("sh") is None, reason="sh needed")
def test_collector_step_fails_clearly_without_its_binary(tmp_path):
    config = _config(otel={"binary": str(tmp_path / "missing" / "otelcol-contrib")})
    step = subprocess.run(
        shlex.split(_collector_command(config, BENCH_DIR)),
        env={**os.environ, "SLURM_JOB_ID": "1"},
        capture_output=True,
        text=True,
    )
    assert step.returncode == 127
    assert "OTel collector binary not found" in step.stderr


def test_script_runs_the_collector_in_a_container_with_the_job_dir_mounted_when_one_is_set():
    config = _config(otel={"container": "/shared/images/otelcol.sqsh", "binary": "/otelcol-contrib"})
    line = _collector_line(_script(config))
    assert "--container-image=/shared/images/otelcol.sqsh" in line
    assert "--no-container-mount-home" in line
    # The job dir holds the config and receives the copied jsonl; the node-local dir is the container's own /tmp.
    assert f"--container-mounts={BENCH_DIR}:{BENCH_DIR}" in line
    assert f"--container-workdir={BENCH_DIR}" in line
    assert "src=$(command -v /otelcol-contrib)" in line
    assert f'"$dir"/otelcol-contrib --config {collector_config_path(BENCH_DIR)}' in line
    assert line.rstrip().endswith("&")


def test_script_forwards_the_token_from_the_job_environment_not_a_literal(monkeypatch):
    monkeypatch.setenv("OTEL_TOKEN", "secret-token")
    line = next(
        line for line in _script(_config()).splitlines() if "--output=logs/otel_collector-$SLURM_JOB_ID.log" in line
    )
    assert "OTEL_TOKEN=${OTEL_TOKEN}" in line
    assert "SLURM_JOB_ID=${SLURM_JOB_ID}" in line
    assert "secret-token" not in line


def test_local_only_script_keeps_collection_without_forwarding_the_token():
    script = _script(_config(otel={"remote_export": False}, driver=_DRIVER_WITH_INSTALL))
    assert "--output=logs/otel_collector-$SLURM_JOB_ID.log" in script
    assert "NEMO_GYM_OTEL_ENABLED=1" in _driver_line(script)
    assert "NEMO_GYM_OTEL_SPAN_GROUPS=default,per_rollout,sandbox" in _driver_line(script)
    assert 'export OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:$GYM_OTEL_HTTP_PORT"' in script
    assert "OTEL_TOKEN" not in script
    assert "DRIVER_RC=$?" in script


def test_script_copies_a_binary_on_shared_storage_and_never_runs_it_there():
    config = _config(otel={"binary": "/shared/tools/otelcol-contrib"})
    line = _collector_line(_script(config))
    assert "src=$(command -v /shared/tools/otelcol-contrib)" in line
    assert "/shared/tools/otelcol-contrib --config" not in line
    assert f'"$dir"/otelcol-contrib --config {collector_config_path(BENCH_DIR)}' in line
    assert "--container" not in line


def _picked_collector_ports(script: str, job_id: int, tried: str = "") -> tuple[int, int, int]:
    """Run job.sh's choice of collector ports as it runs on the collector's node, and read the ports it exported.

    `tried` lists the first ports of slots an earlier start of the job's collector could not bind. The job
    directory's collector config is the one submit wrote, unless a test wrote another one already.
    """
    start = script.index("gym_otel_pick_ports() {")
    end = script.index("\n}\n", start) + len("\n}\n")
    block = (
        script[start:end]
        + f"GYM_OTEL_TRIED={shlex.quote(tried)}\ngym_otel_pick_ports\n"
        + 'echo "$GYM_OTEL_GRPC_PORT $GYM_OTEL_HTTP_PORT $GYM_OTEL_HEALTH_PORT"'
    )
    with tempfile.TemporaryDirectory() as directory:
        if str(collector_config_path(BENCH_DIR)) in block:
            current = Path(directory) / "collector.yaml"
            current.write_text(render_collector_config(_config(), "scicode", BENCH_DIR))
            block = block.replace(str(collector_config_path(BENCH_DIR)), str(current))
        picked = subprocess.run(
            ["bash", "-c", block],
            env={"PATH": os.environ["PATH"], "SLURM_JOB_ID": str(job_id)},
            text=True,
            capture_output=True,
            check=True,
        )
    grpc, http, health = (int(port) for port in picked.stdout.split()[-3:])
    return grpc, http, health


def test_two_jobs_on_one_node_get_different_collector_ports():
    script = _script(_config())
    first, second = _picked_collector_ports(script, 1000), _picked_collector_ports(script, 1001)
    assert not set(first) & set(second)
    for ports in (first, second):
        assert ports[1:] == (ports[0] + 1, ports[0] + 2)
        assert all(4320 <= port <= 5599 for port in ports)


def test_the_collector_skips_ports_another_process_already_holds():
    script = _script(_config())
    free = _picked_collector_ports(script, 2000)
    holder = socket.socket()
    try:
        holder.bind(("127.0.0.1", free[1]))
        holder.listen()
        taken = _picked_collector_ports(script, 2000)
    finally:
        holder.close()
    assert free[1] not in taken and taken != free


def test_the_collector_leaves_the_ports_of_the_jobs_own_services_free():
    # Job id 372 starts at the slot 5436-5438, and port 5437 is the policy's: it starts after the collector.
    services = {"policy": {"type": "vllm", "container": "vllm:latest", "model": "/checkpoint", "port": 5437}}
    picked = _picked_collector_ports(_script(_config(services=services)), 372)
    assert 5437 not in picked
    assert picked == (5439, 5440, 5441)


@pytest.mark.parametrize(
    "flag",
    [
        "--dashboard-port=4322",
        "--dashboard-port 4322",
        '--dashboard-port="4322"',
        "--dashboard-port '4322'",
        "'--dashboard-port=4322'",
        # Not valid shell: the quotes are dropped and the flag still counts.
        '--dashboard-port=4322 --note "unclosed',
    ],
)
def test_the_collector_leaves_a_port_a_raw_flag_sets_free(flag):
    # Job id 426 starts at the slot 4320-4322, and the Ray head binds its dashboard on 4322 after the collector starts.
    # The shell passes Ray the port without the quotes.
    services = {
        "policy": {"type": "vllm", "container": "vllm:latest", "model": "/checkpoint", "port": 8000},
        "head": {"type": "ray", "container": "ray:latest", "extra_args": f"--include-dashboard=true {flag}"},
    }
    picked = _picked_collector_ports(_script(_config(services=services)), 426)
    assert 4322 not in picked
    assert picked == (4323, 4324, 4325)


@pytest.mark.parametrize("flag", ["--dashboard-port=$PORT", "--dashboard-port", "--dashboard-port=", "--import 4322"])
def test_a_raw_flag_without_a_literal_port_reserves_nothing(flag):
    services = {"head": {"type": "ray", "container": "ray:latest", "extra_args": f"--include-dashboard=true {flag}"}}
    driver = {"container": "gym:latest", "benchmarks": {"scicode": {}}}
    assert 4322 not in _collector_reserved_ports(_config(services=services, driver=driver))


@pytest.mark.skipif(not os.path.exists("/proc/net/tcp"), reason="reads the node's sockets from /proc")
def test_the_collector_skips_ports_held_on_another_address_of_the_node():
    # A listener on another of the node's addresses refuses connections to 127.0.0.1, yet the collector's 0.0.0.0
    # bind fails on its port.
    script = _script(_config())
    free = _picked_collector_ports(script, 2100)
    holder = socket.socket()
    try:
        holder.bind(("127.0.0.2", free[0]))
        holder.listen()
        taken = _picked_collector_ports(script, 2100)
    finally:
        holder.close()
    assert free[0] not in taken and taken != free


def test_the_collector_skips_the_ports_an_earlier_start_could_not_bind():
    script = _script(_config())
    first = _picked_collector_ports(script, 2200)
    again = _picked_collector_ports(script, 2200, tried=f"{first[0] - 300} {first[0]}")
    assert not set(again) & set(first)


def test_a_collector_config_from_an_older_launcher_keeps_the_fixed_ports(tmp_path):
    # A resubmit by a launcher from before the per-job ports writes a collector config on the fixed ones.
    bench_dir = tmp_path / "gym-job-x" / "scicode"
    (bench_dir / "otel").mkdir(parents=True)
    config = _config()
    (bench_dir / "otel" / "collector.yaml").write_text(
        render_collector_config(config, "scicode", bench_dir, job_ports=False)
    )
    assert _picked_collector_ports(_script(config, bench_dir), 1000) == FIXED_COLLECTOR_PORTS


def test_the_driver_sends_to_the_port_the_job_picked():
    script = _script(_config(driver=_DRIVER_WITH_INSTALL))
    export = 'export OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:$GYM_OTEL_HTTP_PORT"'
    # Exported once the ports are picked and before any step starts, so the driver and its servers inherit it.
    assert script.index("# Telemetry collector for this job") < script.index(export)
    assert script.index(export) < script.index("logs/otel_collector-") < script.index(_driver_line(script))
    assert "OTEL_EXPORTER_OTLP_ENDPOINT=" not in _driver_line(script)


def test_script_waits_for_the_collector_before_starting_the_model_service():
    script = _script(_config())
    assert "Waiting for otel_collector at http://localhost:${GYM_OTEL_HEALTH_PORT}" in script
    # The policy's step starts with the ports the collector ended on in its environment.
    assert script.index('"  otel_collector ready."') < script.index("# service: policy")
    assert "for _i in $(seq 1 300); do" in script  # 300 s, one probe a second


_FAKE_OTELCOL = Path(__file__).parent / "fixtures" / "fake_otelcol.py"
_NEEDS_SHELL_TOOLS = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("bash", "curl", "mktemp")), reason="bash, curl and mktemp needed"
)


def _fake_slurm_tools(tmp_path: Path) -> Path:
    """A bin directory with an `srun` that runs its step right here and a stand-in `otelcol-contrib`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    srun = bin_dir / "srun"
    srun.write_text(
        "#!/bin/sh\n"
        "out=/dev/null\n"
        "while [ $# -gt 0 ]; do\n"
        "    case $1 in --output=*) out=${1#--output=} ;; --*) ;; *) break ;; esac\n"
        "    shift\n"
        "done\n"
        'exec "$@" > "$out" 2>&1\n'
    )
    collector = bin_dir / "otelcol-contrib"
    collector.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(_FAKE_OTELCOL))} "$@"\n')
    for tool in (srun, collector):
        tool.chmod(0o755)
    return bin_dir


def _start_collector(bin_dir: Path, job_dir: Path, job_id: int, *, otel=None, **env: str) -> subprocess.Popen:
    """Run job.sh's collector start for one job as its batch shell would; then print the health port and endpoint it
    ended on, and what that health check answers."""
    bench_dir = job_dir / "scicode"
    (bench_dir / "otel").mkdir(parents=True)
    (bench_dir / "logs").mkdir()
    config = _config(otel={"binary": str(bin_dir / "otelcol-contrib"), **(otel or {})})
    (bench_dir / "otel" / "collector.yaml").write_text(render_collector_config(config, "scicode", bench_dir))
    script = _script(config, bench_dir)
    start = script.index("# Telemetry collector for this job")
    end = script.index("\nesac\n", start) + len("\nesac\n")
    report = (
        'echo "PICKED $GYM_OTEL_HEALTH_PORT $OTEL_EXPORTER_OTLP_ENDPOINT"\n'
        'curl -sf "http://localhost:$GYM_OTEL_HEALTH_PORT/"\n'
    )
    return subprocess.Popen(
        ["bash", "-c", script[start:end] + report],
        cwd=bench_dir,
        env={"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "SLURM_JOB_ID": str(job_id), **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


def _finish(jobs: dict[int, subprocess.Popen]) -> dict[int, str]:
    """Each job's output once its collector start is over. The collectors the jobs left running are stopped."""
    try:
        return {job_id: job.communicate(timeout=60)[0] for job_id, job in jobs.items()}
    finally:
        for job_id, job in jobs.items():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(job.pid, signal.SIGKILL)
            for leftover in glob.glob(f"/tmp/gym-otel-{job_id}.*"):
                shutil.rmtree(leftover, ignore_errors=True)


@_NEEDS_SHELL_TOOLS
def test_two_jobs_whose_ids_pick_the_same_ports_each_start_a_collector_of_their_own(tmp_path):
    # Job ids 426 apart pick the same first slot, and both collectors start before either binds. At least one job
    # must retry, but both may retry before each owns all three ports. Each must recover before sending telemetry.
    bin_dir = _fake_slurm_tools(tmp_path)
    barrier = tmp_path / "bind"
    jobs = {
        job_id: _start_collector(bin_dir, tmp_path / str(job_id), job_id, FAKE_OTELCOL_BARRIER=str(barrier))
        for job_id in (852271, 852697)
    }
    deadline = time.monotonic() + 30
    while not all(Path(f"{barrier}.{job_id}").exists() for job_id in jobs):
        assert time.monotonic() < deadline, "the collectors never started"
        time.sleep(0.05)
    barrier.touch()
    outputs = _finish(jobs)

    health_ports = set()
    for job_id, output in outputs.items():
        assert jobs[job_id].returncode == 0, output
        assert "otel_collector ready." in output
        health, endpoint = re.search(r"PICKED (\d+) (\S+)", output).groups()
        assert endpoint == f"http://localhost:{int(health) - 1}"
        # The health check that let the job go on is its own collector's.
        assert output.endswith(f"Gym telemetry collector of Slurm job {job_id}")
        health_ports.add(health)
    assert len(health_ports) == 2
    assert any("otel_collector exited on ports" in output for output in outputs.values())


@_NEEDS_SHELL_TOOLS
def test_a_collector_that_cannot_bind_its_ports_starts_again_on_other_ports(tmp_path):
    # A socket bound to the first-choice port without listening: no probe sees it, but the collector's bind fails.
    first = _picked_collector_ports(_script(_config()), 852300)
    holder = socket.socket()
    holder.bind(("0.0.0.0", first[0]))
    try:
        job = _start_collector(_fake_slurm_tools(tmp_path), tmp_path / "job", 852300)
        output = _finish({852300: job})[852300]
    finally:
        holder.close()
    assert job.returncode == 0, output
    assert f"otel_collector exited on ports {first[0]}-{first[2]}. The end of its log:" in output
    assert "address already in use" in output.lower()
    assert "otel_collector ready." in output
    assert int(re.search(r"PICKED (\d+)", output).group(1)) not in first


@_NEEDS_SHELL_TOOLS
def test_a_health_check_that_names_another_job_never_counts_as_this_jobs_collector(tmp_path):
    # The step is alive and its health port answers, but not with this job's id: another job's collector holds it.
    job = _start_collector(
        _fake_slurm_tools(tmp_path),
        tmp_path / "job",
        852400,
        otel={"health_check_timeout_seconds": 3},
        FAKE_OTELCOL_BODY="Gym telemetry collector of Slurm job 852826",
    )
    output = _finish({852400: job})[852400]
    assert job.returncode == 1
    assert "otel_collector did not become healthy after 3 seconds." in output
    assert "otel_collector ready." not in output


def test_script_flushes_the_collector_after_the_driver_and_keeps_the_driver_exit_code():
    script = _script(_config())
    tail = script[script.index("--output=logs/driver-$SLURM_JOB_ID.log") :]
    assert "DRIVER_RC=$?" in tail
    assert 'pkill -TERM -u "$USER" -f -- ' in tail
    assert tail.rstrip().endswith("exit $DRIVER_RC")
    assert tail.index("sleep 20") < tail.index("pkill -TERM") < tail.index("kill -0 $OTEL_COLLECTOR_PID")
    # srun only gets TERM as a last resort, after the collector had its chance to flush.
    assert tail.index("kill -0 $OTEL_COLLECTOR_PID") < tail.index("kill -TERM $OTEL_COLLECTOR_PID")


def _write_tool(bin_dir: Path, name: str, script: str) -> None:
    (bin_dir / name).write_text(script)
    (bin_dir / name).chmod(0o755)


def _run_job_with_exports(tmp_path: Path, monkeypatch, exports: dict, *, gym_exit_code: int = 0, collector: str = ""):
    """Run a whole job.sh with stand-ins for srun, the collector, `gym` and the export step.

    Returns the batch script's result and, if `evalrdl` ran, the traces and the trajectory its upload would hold.
    """
    monkeypatch.setattr(slurm_script, "FINAL_SCRAPE_GRACE_SECONDS", 0)
    monkeypatch.setattr(slurm_script, "_FLUSH_REQUEST_POLL_SECONDS", 0.1, raising=False)
    job_id = str(500_000_000 + os.getpid())
    bench_dir = tmp_path / "gym-job-x" / "scicode"
    for name in ("otel", "logs", "artifacts"):
        (bench_dir / name).mkdir(parents=True)
    bin_dir = _fake_slurm_tools(tmp_path)
    python = shlex.quote(sys.executable)
    # A shell that stays the parent of the stand-in, so it can write one more span when it is asked to stop.
    _write_tool(
        bin_dir,
        "otelcol-contrib",
        "#!/bin/sh\n"
        'echo start >> "$GYM_OTEL_LOCAL_DIR/traces.jsonl"\n'
        f'{python} {shlex.quote(str(_FAKE_OTELCOL))} "$@" & child=$!\n'
        "trap 'echo flushed >> \"$GYM_OTEL_LOCAL_DIR/traces.jsonl\"; kill $child; exit 0' TERM\n"
        f"{collector}\n"
        "while :; do sleep 0.1; done\n",
    )
    # The stand-in's command line starts with its shell; the anchored pattern has a test of its own.
    _write_tool(
        bin_dir,
        "pkill",
        f'#!/bin/bash\nfor last; do :; done\nexec {shlex.quote(shutil.which("pkill"))} -TERM -f -- "${{last#^}}"\n',
    )
    _write_tool(bin_dir, "gym", f"#!/bin/sh\necho rollout > artifacts/rollouts.jsonl\nexit {gym_exit_code}\n")
    upload = tmp_path / "upload"
    _write_tool(
        bin_dir,
        "python3",
        "#!/bin/sh\n"
        f'[ "$2" = nemo_gym.orchestration.export_step ] || exec {python} "$@"\n'
        "case $3 in\n"
        "atif) mkdir -p exports/atif && echo trajectory > exports/atif/0.json ;;\n"
        f"evalrdl) cat otel/traces.jsonl exports/atif/0.json > {shlex.quote(str(upload))} 2>/dev/null ;;\n"
        "esac\n",
    )
    config = _config(
        services={},
        driver={"container": "gym:latest", "benchmarks": {"scicode": {}}},
        job={"output_path": str(tmp_path), "export": exports},
        otel={"endpoint": None, "remote_export": False, "binary": str(bin_dir / "otelcol-contrib")},
    )
    (bench_dir / "otel" / "collector.yaml").write_text(render_collector_config(config, "scicode", bench_dir))
    job = subprocess.Popen(
        ["bash", "-c", _script(config, bench_dir)],
        cwd=bench_dir,
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "SLURM_JOB_ID": job_id, "USER": "me"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    output = _finish({int(job_id): job})[int(job_id)]
    driver_log = (bench_dir / "logs" / f"driver-{job_id}.log").read_text()
    uploaded = upload.read_text().split() if upload.exists() else None
    return job.returncode, uploaded, (bench_dir / "otel" / "traces.jsonl"), output + driver_log


_NEEDS_JOB_TOOLS = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("bash", "curl", "mktemp", "pkill")),
    reason="bash, curl, mktemp and pkill needed",
)


@_NEEDS_JOB_TOOLS
@pytest.mark.parametrize("order", [("evalrdl", "atif"), ("atif", "evalrdl")])
def test_an_upload_holds_the_flushed_traces_and_the_trajectories_in_either_export_order(tmp_path, monkeypatch, order):
    settings = {"atif": {"agent_version": "1"}, "evalrdl": {}}

    rc, uploaded, traces, log = _run_job_with_exports(tmp_path, monkeypatch, {name: settings[name] for name in order})

    assert rc == 0, log
    assert uploaded == ["start", "flushed", "trajectory"], log
    # Stopped once: the shutdown after the driver finds the collector already gone.
    assert traces.read_text().split() == ["start", "flushed"]


@_NEEDS_JOB_TOOLS
def test_a_failed_evaluation_still_flushes_the_collector_and_uploads_nothing(tmp_path, monkeypatch):
    rc, uploaded, traces, log = _run_job_with_exports(tmp_path, monkeypatch, {"evalrdl": {}}, gym_exit_code=3)

    assert rc == 3, log
    assert uploaded is None
    assert traces.read_text().split() == ["start", "flushed"]


@_NEEDS_JOB_TOOLS
def test_a_collector_that_already_died_does_not_hold_up_the_upload(tmp_path, monkeypatch):
    dies = "while [ ! -e artifacts/rollouts.jsonl ]; do sleep 0.05; done; kill $child; exit 1"

    rc, uploaded, _, log = _run_job_with_exports(tmp_path, monkeypatch, {"evalrdl": {}}, collector=dies)

    assert rc == 0, log
    assert uploaded == ["start"], log


@_NEEDS_JOB_TOOLS
def test_a_collector_that_is_cut_off_is_reported_and_the_upload_still_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(slurm_script, "SHUTDOWN_WAIT_SECONDS", 1)

    rc, uploaded, _, log = _run_job_with_exports(tmp_path, monkeypatch, {"evalrdl": {}}, collector="trap '' TERM")

    assert rc == 0, log
    assert uploaded == []
    assert "the exports may miss telemetry" in log


def test_only_an_export_that_uploads_the_directory_stops_the_collector_early():
    job = {"output_path": "/remote/jobs", "export": {"atif": {"agent_version": "1"}}}
    assert "GYM_TELEMETRY_FLUSH" not in _script(_config(job=job))
    job["export"]["evalrdl"] = {}
    assert "GYM_TELEMETRY_FLUSH" in _script(_config(job=job))
    assert "GYM_TELEMETRY_FLUSH" not in _script(_config(job=job, otel={"enabled": False}))


def _pkill_regex(script, job_id):
    """The regular expression pkill receives once the batch shell has expanded the pattern's words."""
    line = next(line for line in script.splitlines() if "pkill -TERM" in line)
    words = line[line.index(" -- ") + len(" -- ") : line.index(" || true")]
    printed = subprocess.run(
        ["bash", "-c", f"printf %s {words}"],
        env={**os.environ, "SLURM_JOB_ID": job_id},
        capture_output=True,
        text=True,
    )
    return printed.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash needed")
def test_the_shutdown_signals_only_this_jobs_node_local_collector():
    # The srun and the shell that launched the collector carry the same `--config <path>`; a TERM to srun makes
    # Slurm kill the step before the flush and the copy complete.
    script = _script(_config())
    regex = _pkill_regex(script, "4242")
    config_arg = f"--config {collector_config_path(BENCH_DIR)}"
    assert re.search(regex, f"/tmp/gym-otel-4242.Xy12Ab/otelcol-contrib {config_arg}")
    assert not re.search(regex, f"/tmp/gym-otel-4243.Xy12Ab/otelcol-contrib {config_arg}")
    assert not re.search(regex, f"otelcol-contrib {config_arg}")
    collector_step = _collector_line(script)
    assert not re.search(regex, collector_step[collector_step.index("srun") :])
    assert not re.search(regex, " ".join(shlex.split(_collector_command(_config(), BENCH_DIR))))


def test_a_resumable_script_ends_its_own_chain_before_the_flush_reads_the_driver_status():
    driver = {"container": "gym:latest", "policy_model": "policy", "benchmarks": {"scicode": {"resumable": {}}}}
    script = _script(_config(driver=driver))
    tail = script[script.index("--output=logs/driver-$SLURM_JOB_ID.log") :]
    # The epilogue returns the driver's status, which the flush keeps as the job's.
    assert render_resume_epilogue() + "\nDRIVER_RC=$?" in tail
    assert tail.rstrip().endswith("exit $DRIVER_RC")


def _driver_line(script):
    return next(line for line in script.splitlines() if "--output=logs/driver-$SLURM_JOB_ID.log" in line)


_DRIVER_WITH_INSTALL = {
    "container": "gym:latest",
    "policy_model": "policy",
    "benchmarks": {"scicode": {}},
    "gym_install": {"ref": "main"},
}


def test_script_switches_on_gym_lens_telemetry_toward_the_collector():
    script = _script(_config(driver=_DRIVER_WITH_INSTALL))
    line = _driver_line(script)
    assert "NEMO_GYM_OTEL_ENABLED=1" in line
    assert "NEMO_GYM_OTEL_RUN_ID=gym-job-20260921T100000Z-abc123" in line  # pragma: allowlist secret
    assert "NEMO_GYM_OTEL_SPAN_GROUPS=default,verify" in line
    # The endpoint is the job's own collector port, which job.sh exports for every step.
    assert "OTEL_EXPORTER_OTLP_ENDPOINT=" not in line
    assert "OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf" in line
    assert _sync_extras(script) == " --extra telemetry --extra sandbox --extra ray"


def test_script_installs_the_sdk_of_a_configured_exporter():
    run = {
        "mlflow_tracking_uri": "https://tracking.example",
        "mlflow_experiment_name": "gym",
        "mlflow_run_name": "run",
    }
    driver = {**_DRIVER_WITH_INSTALL, "benchmarks": {"scicode": {"run": run}}}
    assert (
        _sync_extras(_script(_config(driver=driver)))
        == " --extra telemetry --extra mlflow --extra sandbox --extra ray"
    )


def test_script_skips_the_sdk_of_a_partly_configured_exporter():
    # A tracking URI alone (a registry lookup) opens no exporter, so needs no SDK.
    driver = {**_DRIVER_WITH_INSTALL, "benchmarks": {"scicode": {"run": {"mlflow_tracking_uri": "https://x"}}}}
    assert _sync_extras(_script(_config(driver=driver))) == " --extra telemetry --extra sandbox --extra ray"


@pytest.mark.parametrize("section", ["prepare", "run"])
def test_script_installs_mlflow_for_gitlab_dataset_storage(section):
    # A tracking URI and token without an experiment open no exporter, but a GitLab download needs mlflow.
    creds = {"mlflow_tracking_uri": "https://gitlab.example", "mlflow_tracking_token": "token"}
    driver = {**_DRIVER_WITH_INSTALL, "benchmarks": {"scicode": {section: creds}}}
    script = _script(_config(driver=driver))
    assert _sync_extras(script) == " --extra telemetry --extra mlflow --extra sandbox --extra ray"
    assert "uv pip install" not in script


def test_script_installs_mlflow_once_for_an_exporter_and_gitlab_storage():
    run = {
        "mlflow_tracking_uri": "https://tracking.example",
        "mlflow_tracking_token": "token",
        "mlflow_experiment_name": "gym",
        "mlflow_run_name": "run",
    }
    driver = {**_DRIVER_WITH_INSTALL, "benchmarks": {"scicode": {"prepare": run, "run": run}}}
    script = _script(_config(driver=driver))
    assert _sync_extras(script) == " --extra telemetry --extra mlflow --extra sandbox --extra ray"
    assert script.count("--extra mlflow") == 1
    assert "uv pip install" not in script


def test_script_lets_an_explicit_driver_env_win_over_telemetry_defaults():
    driver = {**_DRIVER_WITH_INSTALL, "env": {"OTEL_EXPORTER_OTLP_ENDPOINT": "lit:http://elsewhere:4318"}}
    line = _driver_line(_script(_config(driver=driver)))
    assert "OTEL_EXPORTER_OTLP_ENDPOINT=http://elsewhere:4318" in line
    assert "OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318" not in line
    assert "NEMO_GYM_OTEL_ENABLED=1" in line


def test_script_ships_gym_logs_by_default_and_can_switch_them_off():
    line = _driver_line(_script(_config(driver=_DRIVER_WITH_INSTALL)))
    assert "NEMO_GYM_OTEL_LOGS_ENABLED=1" in line
    # No per-signal logs endpoint: the pinned nemo-lens builds the log exporter from
    # OTEL_EXPORTER_OTLP_PROTOCOL like the span and metric exporters, so logs follow the shared
    # endpoint and protocol in every environment.
    assert "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT" not in line
    assert "OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf" in line
    off = _config(driver=_DRIVER_WITH_INSTALL, otel={"gym_logs": False})
    assert "NEMO_GYM_OTEL_LOGS_ENABLED=0" in _driver_line(_script(off))


def test_script_honours_configured_gym_span_groups():
    config = _config(driver=_DRIVER_WITH_INSTALL, otel={"gym_span_groups": "per_rollout,sandbox"})
    assert "NEMO_GYM_OTEL_SPAN_GROUPS=per_rollout,sandbox" in _driver_line(_script(config))


def _policy_line(script):
    return next(line for line in script.splitlines() if "--output=logs/policy-$SLURM_JOB_ID.log" in line)


def test_vllm_traces_are_off_by_default():
    assert "--otlp-traces-endpoint" not in _script(_config())


def test_vllm_traces_point_the_engine_at_the_collector_over_http():
    line = _policy_line(_script(_config(otel={"vllm_traces": True})))
    assert "--otlp-traces-endpoint http://localhost:${GYM_OTEL_HTTP_PORT}/v1/traces" in line
    assert "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf" in line
    assert "OTEL_SERVICE_NAME=gym-vllm/policy" in line


def test_vllm_traces_keep_the_services_own_flags_and_let_its_env_win():
    config = _config(
        services={
            "policy": {
                "type": "vllm",
                "container": "vllm:latest",
                "model": "/checkpoint",
                "port": 8000,
                "extra_args": "--max-model-len 8192",
                "env": {"OTEL_SERVICE_NAME": "lit:mine"},
            }
        },
        otel={"vllm_traces": True, "component": "engine"},
    )
    line = _policy_line(_script(config))
    assert "--max-model-len 8192 --otlp-traces-endpoint" in line
    assert "OTEL_SERVICE_NAME=mine" in line
    assert "OTEL_SERVICE_NAME=engine/policy" not in line
    assert "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf" in line


def test_vllm_traces_need_the_collector():
    assert "--otlp-traces-endpoint" not in _script(_config(otel={"enabled": False, "vllm_traces": True}))


def test_vllm_traces_skip_a_tier_whose_api_server_is_on_another_node():
    config = _config(
        services={
            "policy": {
                "type": "vllm_pd",
                "container": "vllm:latest",
                "model": "/checkpoint",
                "port": 8000,
                "prefill": {"node_pool": "prefill"},
                "decode": {"node_pool": "decode"},
            }
        },
        compute={
            "cluster-a": {
                "type": "slurm",
                "account": "acct",
                "hostname": None,
                "node_pools": {"prefill": {"partition": "batch"}, "decode": {"partition": "batch"}},
            }
        },
        otel={"vllm_traces": True},
    )
    script = _script(config)
    traced = [line for line in script.splitlines() if "--otlp-traces-endpoint" in line]
    assert len(traced) == 1
    assert "--port 8001" in traced[0]  # the prefill tier, on the collector's node


def test_script_leaves_the_driver_alone_when_disabled():
    script = _script(_config(otel={"enabled": False}, driver=_DRIVER_WITH_INSTALL))
    assert "NEMO_GYM_OTEL" not in script
    assert "uv sync --locked" in script
    assert "[telemetry]" not in script


def test_script_has_no_collector_when_disabled():
    script = _script(_config(otel={"enabled": False}))
    assert "otel_collector" not in script
    assert "DRIVER_RC" not in script


def test_script_has_a_collector_without_a_model_service():
    config = _config(services={}, driver={"container": "gym:latest", "benchmarks": {"scicode": {}}})
    script = _script(config)
    assert "otel_collector" in script
    assert "NEMO_GYM_OTEL_ENABLED=1" in _driver_line(script)


# ---------------------------------------------------------------------------
# executor
# ---------------------------------------------------------------------------


class _FakeConnection(LocalConnection):
    def __init__(self, replies):
        self._replies = replies
        self.commands = []

    def run(self, commands):
        if "__GYM_MISSING_COLLECTOR" in commands[0]:
            return ""
        self.commands.append(commands)
        return self._replies.pop(0)


def _install(monkeypatch, conn, tmp_path):
    monkeypatch.setattr(slurm_chain, "get_connection", lambda hostname: conn)
    monkeypatch.setattr(slurm_judge_job, "get_connection", lambda hostname: conn)
    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: conn)
    monkeypatch.setattr(slurm_executor, "_validate_mounts", lambda config, connection: None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


_DRIVER_WITHOUT_INSTALL = {"container": "gym:latest", "policy_model": "policy", "benchmarks": {"scicode": {}}}


def _executor_config(tmp_path, **overrides):
    """A submittable config: Gym telemetry is on by default, so the driver needs a checkout to install it from."""
    return _config(**{"job": {"output_path": str(tmp_path / "jobs")}, "driver": _DRIVER_WITH_INSTALL, **overrides})


def test_submit_fails_when_gym_telemetry_has_no_checkout_to_install_it_from(tmp_path, monkeypatch):
    monkeypatch.setenv("OTEL_TOKEN", "secret-token")
    conn = _FakeConnection([])
    _install(monkeypatch, conn, tmp_path)

    with pytest.raises(ValueError, match=r"driver\.gym_install.*otel\.gym_telemetry: false"):
        SlurmExecutor().run(_executor_config(tmp_path, driver=_DRIVER_WITHOUT_INSTALL))

    assert conn.commands == []


def test_gym_telemetry_off_keeps_the_collector_and_skips_lens():
    script = _script(_config(otel={"gym_telemetry": False}, driver=_DRIVER_WITH_INSTALL))
    assert "--output=logs/otel_collector-$SLURM_JOB_ID.log" in script
    assert "NEMO_GYM_OTEL_ENABLED" not in script
    assert _sync_extras(script) == " --extra sandbox --extra ray"


def test_submit_without_a_token_stages_and_persists_local_only_collection(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("OTEL_TOKEN", raising=False)
    conn = _FakeConnection(["__GYM_JOB:scicode:0:111 "])
    _install(monkeypatch, conn, tmp_path)

    record = SlurmExecutor().run(_executor_config(tmp_path, otel={"endpoint": None, "service_name": None}))

    bench_dir = Path(record.run_dir) / "scicode"
    collector = yaml.safe_load((bench_dir / "otel" / "collector.yaml").read_text())
    assert set(collector["exporters"]) == {"file/metrics", "file/traces", "file/logs"}
    assert "OTEL_TOKEN" not in (bench_dir / "job.sh").read_text()
    assert not conn.commands[0][0].startswith("export ")
    resolved = yaml.safe_load((Path(record.run_dir) / RESOLVED_CONFIG_NAME).read_text())
    assert resolved["otel"]["enabled"] is True
    assert resolved["otel"]["remote_export"] is False
    assert "otel.remote_export=false" in caplog.text


def test_submit_fails_when_the_destination_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("OTEL_TOKEN", "secret-token")
    config = _executor_config(tmp_path)
    config.otel.endpoint = None
    with pytest.raises(ValueError, match="otel.endpoint"):
        SlurmExecutor().run(config, dry_run=True)


def test_dry_run_without_a_token_keeps_local_collection(tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.delenv("OTEL_TOKEN", raising=False)
    SlurmExecutor().run(_executor_config(tmp_path), dry_run=True)
    out = capsys.readouterr().out
    assert "file/metrics" in out
    assert "otlp_http/managed" not in out
    assert "OTEL_TOKEN" not in out
    assert "otel.remote_export=false" in caplog.text


def test_missing_local_collector_stops_before_sbatch(tmp_path, monkeypatch):
    conn = LocalConnection()
    _install(monkeypatch, conn, tmp_path)
    config = _executor_config(tmp_path, otel={"remote_export": False, "binary": str(tmp_path / "missing")})
    with pytest.raises(ValueError, match="otel.binary"):
        SlurmExecutor().run(config)
    assert not (tmp_path / "jobs").exists()


def test_explicit_local_only_submit_ignores_available_credentials(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("NVAUTH_TOKEN", "unused-secret")
    conn = _FakeConnection(["__GYM_JOB:scicode:0:111 "])
    _install(monkeypatch, conn, tmp_path)
    config = _executor_config(
        tmp_path, otel={"remote_export": False, "token_env": "NVAUTH_TOKEN", "endpoint": None, "service_name": None}
    )

    record = SlurmExecutor().run(config)

    collector = (Path(record.run_dir) / "scicode" / "otel" / "collector.yaml").read_text()
    assert "file/metrics" in collector
    assert "managed" not in collector
    assert not conn.commands[0][0].startswith("export ")
    assert not [r for r in caplog.records if r.name == obs_module.__name__]


def test_dry_run_prints_the_collector_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OTEL_TOKEN", "secret-token")
    SlurmExecutor().run(_executor_config(tmp_path), dry_run=True)
    out = capsys.readouterr().out
    assert "otel/collector.yaml for benchmark: scicode" in out
    assert "otlp_http/managed" in out
    assert "secret-token" not in out


def test_submit_stages_the_collector_config_and_exports_the_token_only_to_the_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("OTEL_TOKEN", "secret-token")
    conn = _FakeConnection(["__GYM_JOB:scicode:0:111 "])
    _install(monkeypatch, conn, tmp_path)

    record = SlurmExecutor().run(_executor_config(tmp_path))

    bench_dir = Path(record.run_dir) / "scicode"
    collector = yaml.safe_load((bench_dir / "otel" / "collector.yaml").read_text())
    assert _attrs(collector)["run_id"] == (record.gym_job_id, "upsert")
    assert "secret-token" not in (bench_dir / "job.sh").read_text()
    assert "secret-token" not in (bench_dir / "otel" / "collector.yaml").read_text()
    assert "secret-token" not in (Path(record.run_dir) / RESOLVED_CONFIG_NAME).read_text()

    commands = conn.commands[0]
    assert commands[0] == "export OTEL_TOKEN=secret-token"
    assert sum(command.count("out=$(env -u PWD sbatch --parsable ") for command in commands[1:]) == 1


def test_submit_without_otel_neither_stages_nor_exports(tmp_path, monkeypatch):
    monkeypatch.delenv("OTEL_TOKEN", raising=False)
    conn = _FakeConnection(["__GYM_JOB:scicode:0:111 "])
    _install(monkeypatch, conn, tmp_path)

    record = SlurmExecutor().run(_executor_config(tmp_path, otel={"enabled": False}))

    assert not (Path(record.run_dir) / "scicode" / "otel").exists()
    assert not conn.commands[0][0].startswith("export ")


def _engine_rollout_id_statements(doc):
    copy, trim, write = doc["processors"]["transform/engine_rollout_id"]["trace_statements"][0]["statements"]
    pattern = re.search(r'replace_pattern\(cache\["engine_rollout_id"\], "([^"]+)", "([^"]+)"\)', trim)
    # The collector expands `${...}` itself, so OTTL regex syntax is written with `$$`; Go's `${1}` is
    # Python's `\g<1>`.
    regex = pattern.group(1).replace("$$", "$")
    replacement = pattern.group(2).replace("$$", "$").replace("${1}", "\\g<1>")
    return copy, trim, write, regex, replacement


def test_collector_copies_the_rollout_id_out_of_the_engine_request_id_when_vllm_traces_are_on():
    doc = _rendered(_config(otel={"vllm_traces": True}))
    copy, trim, write, regex, replacement = _engine_rollout_id_statements(doc)
    # Derived in the span-local cache; the attribute is written only while absent, so an id the span
    # already carries is never touched, whatever its value (see the collector round trip in the PR).
    assert copy.startswith('set(cache["engine_rollout_id"], attributes["gen_ai.request.id"])')
    assert 'where name == "llm_request"' in copy and 'attributes["nemo.gym.rollout.id"] == nil' in copy
    assert "IsMatch(" in copy, "only Gym's own request ids are derived"
    assert trim.endswith('where cache["engine_rollout_id"] != nil')
    assert write.startswith('set(attributes["nemo.gym.rollout.id"], cache["engine_rollout_id"])')
    assert 'attributes["nemo.gym.rollout.id"] == nil' in write
    assert "attributes[" not in trim, "the trim edits the cache, never an attribute"
    for pipeline in ("traces", "traces/local"):
        processors = doc["service"]["pipelines"][pipeline]["processors"]
        assert processors.index("transform/engine_rollout_id") < processors.index(processors[-2]), pipeline
    # Same semantics in Python's engine as in Go's for these inputs.
    assert re.sub(regex, replacement, "chatcmpl-0-0-5bf494fb") == "0-0"
    assert re.sub(regex, replacement, "chatcmpl-3-0-a2-deadbeef") == "3-0-a2"
    assert re.sub(regex, replacement, "custom.id_7-00c0ffee") == "custom.id_7"
    plain_uuid = "chatcmpl-0123456789abcdef0123456789abcdef"
    assert re.search(regex, plain_uuid) is None, "a request id that is not Gym's is not derived"


def test_collector_leaves_engine_spans_alone_when_vllm_traces_are_off():
    doc = _rendered()
    assert "transform/engine_rollout_id" not in doc["processors"]
    for pipeline in ("traces", "traces/local"):
        assert "transform/engine_rollout_id" not in doc["service"]["pipelines"][pipeline]["processors"]
