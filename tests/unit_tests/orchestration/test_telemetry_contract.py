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
"""What a service type declares about telemetry: where its metrics are, and how it sends its traces."""

from pathlib import Path

import pytest
import yaml

from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.deprecations import translate_deprecated
from nemo_gym.orchestration.executors.otel import (
    _collector_plan,
    collector_host_variables,
    render_collector_config,
    request_id_sources,
    scrape_targets,
)
from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script
from nemo_gym.orchestration.plan import CollectorRef, MetricsEndpoint, RequestIdSource
from nemo_gym.orchestration.services import RayServiceConfig, VllmServiceConfig


POOLS = {"gpu": {"partition": "batch", "nodes": 2, "ntasks_per_node": 1, "gpus_per_node": 8}}


def _vllm(**extra):
    return {"type": "vllm", "container": "img", "model": "/ckpt", "tensor_parallel_size": 8, **extra}


def _config(services, *, traces=None, **otel):
    return SubmitConfig.model_validate(
        {
            "services": services,
            "compute": {"hsg": {"type": "slurm", "account": "a", "node_pools": POOLS}},
            "driver": {"container": "g", "benchmarks": {"b": {"run": {"policy_model": {}}}}},
            "job": {"output_path": "/jobs"},
            "otel": {
                "enabled": True,
                "endpoint": "https://o.example",
                "service_name": "s",
                **({} if traces is None else {"traces": traces}),
                **otel,
            },
        }
    )


def _rendered(config):
    return yaml.safe_load(render_collector_config(config, "b", Path("/jobs/b")))


def test_only_a_component_that_declares_an_endpoint_is_scraped():
    config = _config(
        {
            "policy": _vllm(),
            "cluster": {"type": "ray", "container": "ray:latest"},
            "front": _vllm(
                port=8100,
                tensor_parallel_size=2,
                route={"copies": 2, "front": {"kind": "haproxy", "container": "haproxy:3"}},
            ),
        }
    )
    targets = scrape_targets(config, _collector_plan(config))
    assert [t.component for t in targets] == ["policy", "front/0", "front/1"]
    assert RayServiceConfig(type="ray", container="x").metrics_endpoint() is None


def test_each_copy_is_scraped_where_it_runs_with_its_assigned_port_and_its_own_component_label():
    config = _config({"policy": _vllm(route={"copies": 2, "front": "none"})})
    targets = scrape_targets(config, _collector_plan(config))
    assert [(t.service, t.component, t.host, t.port) for t in targets] == [
        ("policy-0", "policy/0", "localhost", 8000),
        ("policy-1", "policy/1", "${env:GYM_SERVICE_POLICY_1_HOST}", 8000),
    ]
    scrapes = _rendered(config)["receivers"]["prometheus"]["config"]["scrape_configs"]
    copy_one = next(s for s in scrapes if s["job_name"] == "gym-vllm/policy-1")
    assert copy_one["static_configs"][0] == {
        "targets": ["${env:GYM_SERVICE_POLICY_1_HOST}:8000"],
        "labels": {"gym_service": "policy-1", "gym_component": "policy/1"},
    }


def test_a_declared_path_other_than_the_default_is_the_scrape_path(monkeypatch):
    monkeypatch.setattr(VllmServiceConfig, "metrics_endpoint", lambda self: MetricsEndpoint(path="/v2/metrics"))
    scrapes = _rendered(_config({"policy": _vllm()}))["receivers"]["prometheus"]["config"]["scrape_configs"]
    assert scrapes[0]["metrics_path"] == "/v2/metrics"


def test_the_node_exporters_are_scraped_on_every_node_of_the_allocation():
    config = _config({"policy": _vllm(), "judge": _vllm(port=8100)})
    jobs = {s["job_name"]: s for s in _rendered(config)["receivers"]["prometheus"]["config"]["scrape_configs"]}
    assert jobs["dcgm"]["static_configs"][0]["targets"] == ["localhost:9400", "${env:GYM_NODE_1}:9400"]
    assert jobs["node"]["static_configs"][0]["targets"] == ["localhost:9100", "${env:GYM_NODE_1}:9100"]


def test_the_collector_step_lists_the_host_variables_its_yaml_expands():
    config = _config({"policy": _vllm(), "judge": _vllm(port=8100)})
    plan = _collector_plan(config)
    assert collector_host_variables(config, plan) == ["GYM_SERVICE_JUDGE_HOST", "GYM_NODE_1"]
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], Path("/jobs/b"))
    step = script.split("# service: otel_collector\n")[1].split("\n")[0]
    assert "GYM_SERVICE_JUDGE_HOST=${GYM_SERVICE_JUDGE_HOST} GYM_NODE_1=${GYM_NODE_1} srun" in step


def test_vllm_declares_how_it_sends_traces_and_the_rest_do_not():
    injection = VllmServiceConfig(type="vllm", container="i", model="m").trace_injection(
        CollectorRef(host="collector", port=4318), "gym-vllm/policy"
    )
    assert injection.extra_args == "--otlp-traces-endpoint http://collector:4318/v1/traces"
    assert injection.env == {
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf",
        "OTEL_SERVICE_NAME": "gym-vllm/policy",
    }
    assert injection.request_id.span_name == "llm_request"
    assert RayServiceConfig(type="ray", container="x").trace_injection(CollectorRef("h", 1), "x") is None


def test_the_collector_gets_one_rollout_id_transform_per_distinct_declaration():
    config = _config({"policy": _vllm()}, traces=True)
    assert len(request_id_sources(config, _collector_plan(config))) == 1
    assert "transform/engine_rollout_id" in _rendered(config)["processors"]
    assert request_id_sources(_config({"policy": _vllm()}), _collector_plan(config)) == []


def test_an_engine_with_another_request_id_declaration_gets_its_own_transform(monkeypatch):
    original = VllmServiceConfig.trace_injection

    def other(self, collector, identity):
        injection = original(self, collector, identity)
        if self.port == 8100:
            return type(injection)(
                injection.extra_args, injection.env, RequestIdSource("root", "rid", "^(.+)_[0-9]+$")
            )
        return injection

    monkeypatch.setattr(VllmServiceConfig, "trace_injection", other)
    config = _config({"policy": _vllm(), "judge": _vllm(port=8100)}, traces=True)
    processors = _rendered(config)["processors"]
    assert {"transform/engine_rollout_id", "transform/engine_rollout_id_2"} <= set(processors)
    statements = processors["transform/engine_rollout_id_2"]["trace_statements"][0]["statements"]
    assert 'attributes["rid"]' in statements[0] and 'name == "root"' in statements[0]


def test_vllm_traces_is_translated_to_the_plain_traces_switch():
    raw = {"otel": {"enabled": True, "vllm_traces": True}, "services": {}, "compute": {}, "driver": {}, "job": {}}
    translated, notices = translate_deprecated(raw)
    assert translated["otel"] == {"enabled": True, "traces": True}
    assert "otel.vllm_traces" in notices[0] and "otel.traces: true" in notices[0]
    with pytest.raises(ValueError, match="both `vllm_traces` and `traces`"):
        translate_deprecated({**raw, "otel": {"vllm_traces": True, "traces": True}})


def test_a_config_with_vllm_traces_validates_with_a_warning_and_traces():
    with pytest.warns(UserWarning, match="`otel.vllm_traces` is deprecated"):
        config = _config({"policy": _vllm()}, vllm_traces=True)
    assert config.otel.traces
