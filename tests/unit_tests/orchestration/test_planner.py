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
import pytest

from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.plan import ResourceRequest
from nemo_gym.orchestration.planner import DRIVER_COMPONENT, plan_slurm


POOLS = {
    "gpu": {"partition": "batch", "nodes": 2, "ntasks_per_node": 1, "gpus_per_node": 8},
    "aux": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 8},
}


def _vllm(port, pool=None, **extra):
    service = {"type": "vllm", "container": "img", "model": "/ckpt", "port": port, **extra}
    return {**service, "node_pool": pool} if pool else service


def _config(services, pools=POOLS, run=None):
    return SubmitConfig.model_validate(
        {
            "services": services,
            "compute": {"hsg": {"type": "slurm", "account": "a", "node_pools": pools}},
            "driver": {"container": "g", "benchmarks": {"b": {"run": run or {"policy_model": {}}}}},
            "job": {"output_path": "/jobs"},
            "otel": {"enabled": False},
        }
    )


def _plan(config):
    return plan_slurm(config, next(iter(config.compute.values())))


def test_a_vllm_service_requests_its_parallelism_and_the_pool_it_is_pinned_to():
    config = _config(
        {"policy": _vllm(8000, "gpu", tensor_parallel_size=4, pipeline_parallel_size=2, number_of_instances=2)}
    )
    request = config.services["policy"].resource_request()
    assert request == ResourceRequest(replicas=2, groups_per_replica=2, gpus_per_group=4, pool="gpu")
    assert request.gpu_total == 16


def test_a_pd_service_asks_for_gpus_per_tier_and_none_for_its_router():
    pd = {
        "type": "vllm_pd",
        "container": "img",
        "model": "/ckpt",
        "prefill": {"node_pool": "gpu", "tensor_parallel_size": 8},
        "decode": {"node_pool": "aux", "tensor_parallel_size": 4},
    }
    config = _config({"llm": pd})
    deployed = config.deployed_services
    assert deployed["llm-prefill"].resource_request().gpu_total == 8
    assert deployed["llm-decode"].resource_request().gpu_total == 4
    assert deployed["llm"].resource_request().gpu_total == 0


def test_the_plan_puts_each_component_on_its_pool_and_the_driver_on_the_policys_first_node():
    config = _config(
        {"policy": _vllm(8000, "gpu", tensor_parallel_size=8, pipeline_parallel_size=2), "judge": _vllm(8100, "aux")},
        run={"policy_model": {"responses_api_models": {"vllm_model": "service:policy"}}},
    )
    plan = _plan(config)
    assert plan.component("policy").nodes == [0, 1] and plan.component("policy").gpu_count == 16
    assert plan.component("judge").nodes == [2]
    assert plan.component("judge").ports == {"port": 8100}
    assert plan.component(DRIVER_COMPONENT).nodes == [0]


def test_a_pd_service_is_planned_as_its_components_with_the_router_as_front():
    pd = {
        "type": "vllm_pd",
        "container": "img",
        "model": "/ckpt",
        "prefill": {"node_pool": "gpu", "tensor_parallel_size": 8},
        "decode": {"node_pool": "aux", "tensor_parallel_size": 8},
    }
    plan = _plan(_config({"llm": pd}))
    by_path = {c.path: c for c in plan.components}
    assert by_path["llm/prefill"].nodes == [0, 1] and by_path["llm/prefill"].component == "prefill"
    assert by_path["llm/decode"].nodes == [2]
    assert by_path["llm"].component == "router" and by_path["llm"].service == "llm"
    assert "nixl_side_channel_port" in by_path["llm/prefill"].ports


def test_a_saved_config_with_a_group_larger_than_a_node_still_loads():
    from nemo_gym.orchestration.config_base import SAVED_CONFIG

    config = SubmitConfig.model_validate(
        {
            "services": {"policy": _vllm(8000, "gpu", tensor_parallel_size=16)},
            "compute": {"hsg": {"type": "slurm", "account": "a", "node_pools": POOLS}},
            "driver": {"container": "g", "benchmarks": {"b": {"run": {"policy_model": {}}}}},
            "job": {"output_path": "/jobs"},
            "otel": {"enabled": False},
        },
        context={SAVED_CONFIG: True},
    )
    assert config.services["policy"].tensor_parallel_size == 16


def test_a_tensor_parallel_group_never_spans_nodes():
    with pytest.raises(ValueError, match=r"tensor_parallel_size=16.*exceeds gpus_per_node \(8\).*share one node"):
        _config({"policy": _vllm(8000, "gpu", tensor_parallel_size=16)})


def test_a_model_that_needs_more_than_a_node_spans_nodes_by_pipeline_stages():
    config = _config({"policy": _vllm(8000, "gpu", tensor_parallel_size=8, pipeline_parallel_size=2)})
    assert _plan(config).component("policy").nodes == [0, 1]


def test_the_plan_is_empty_of_declarative_services():
    services = {
        "policy": _vllm(8000, "gpu", tensor_parallel_size=8, pipeline_parallel_size=2),
        "hosted": {"type": "openai_compatible", "base_url": "https://h.example/v1", "model": "m"},
    }
    assert [c.path for c in _plan(_config(services)).components] == ["policy", DRIVER_COMPONENT]


def _launch(config, name, path=None):
    plan = _plan(config)
    from nemo_gym.orchestration.services import walk_components

    part = dict(walk_components(name, config.services[name]))[path or name]
    return part.launch(plan.component(path or name), plan)


def test_a_vllm_service_launches_one_process_on_the_nodes_of_its_pool_with_its_health_target():
    config = _config({"policy": _vllm(8000, "gpu", tensor_parallel_size=8, pipeline_parallel_size=2)})
    (spec,) = _launch(config, "policy")
    assert spec.name == "policy" and spec.container == "img" and spec.ports == {"port": 8000}
    (process,) = spec.processes
    assert process.nodes == [0, 1] and process.pool == "gpu"
    assert "vllm serve /ckpt" in process.command and "--pipeline-parallel-size 2" in process.command
    assert spec.health.port == 8000 and spec.health.path == "/health" and not spec.health.every_node


def test_a_server_per_node_service_asks_for_a_probe_of_every_node():
    config = _config({"policy": _vllm(8000, "gpu", tensor_parallel_size=8, server_per_node=True)})
    (spec,) = _launch(config, "policy")
    assert spec.processes[0].nodes == [0, 1] and spec.health.every_node
    assert "--tensor-parallel-size 8" in spec.processes[0].command and "ray" not in spec.processes[0].command


def test_the_router_reads_the_nodes_of_its_tiers_from_the_plan():
    pd = {
        "type": "vllm_pd",
        "container": "img",
        "model": "/ckpt",
        "prefill": {"node_pool": "gpu", "tensor_parallel_size": 8},
        "decode": {"node_pool": "aux", "tensor_parallel_size": 8},
    }
    config = _config({"llm": pd})
    (router,) = _launch(config, "llm")
    assert router.name == "llm" and router.processes[0].command.startswith("vllm-router")
    assert '--prefill "http://${gym_nodes[0]}:8001"' in router.processes[0].command
    assert '--decode "http://${gym_nodes[2]}:8002"' in router.processes[0].command
    (prefill,) = _launch(config, "llm", "llm/prefill")
    assert prefill.name == "llm-prefill" and "kv_producer" in prefill.processes[0].command


def test_a_ray_service_launches_a_head_on_the_driver_and_workers_on_the_other_nodes_of_its_pools():
    ray = {"type": "ray", "container": "img", "node_pools": ["gpu", "aux"]}
    config = _config({"policy": _vllm(8000, "gpu", tensor_parallel_size=8, pipeline_parallel_size=2), "cluster": ray})
    head, *workers = _launch(config, "cluster")
    assert head.name == "cluster" and head.processes[0].nodes == [0]
    assert [(w.name, w.processes[0].nodes, w.processes[0].tasks_per_node) for w in workers] == [
        ("cluster_gpu_workers", [1], 1),
        ("cluster_aux_workers", [2], 1),
    ]
    assert "ray status --address" in workers[0].processes[0].pre_command


def test_a_kubernetes_plan_places_nothing_and_counts_the_gpus_of_each_component():
    from nemo_gym.orchestration.planner import plan_kubernetes

    config = SubmitConfig.model_validate(
        {
            "services": {"policy": _vllm(8000, tensor_parallel_size=2, number_of_instances=2)},
            "compute": {"k": {"type": "kubernetes", "namespace": "ns", "pvc_name": "pvc", "gpus_per_node": 8}},
            "driver": {"container": "g", "benchmarks": {"b": {"run": {"policy_model": {}}}}},
            "job": {"output_path": "/jobs"},
        }
    )
    (component,) = plan_kubernetes(config).components
    assert (component.path, component.nodes, component.gpus, component.gpu_count) == ("policy", [], None, 4)
    assert component.ports == {"port": 8000}


def test_two_components_on_one_node_cannot_claim_the_same_port():
    with pytest.raises(ValueError, match=r"'policy' \(port\) and 'judge' \(port\) both use port 8000 on node 2"):
        _plan(_config({"policy": _vllm(8000, "aux"), "judge": _vllm(8000, "aux")}))


def test_the_port_namespace_is_shared_whatever_the_field_is_called():
    pd = {
        "type": "vllm_pd",
        "container": "img",
        "model": "/ckpt",
        "port": 5600,
        "prefill": {"node_pool": "gpu", "tensor_parallel_size": 8},
        "decode": {"node_pool": "aux", "tensor_parallel_size": 8},
    }
    with pytest.raises(ValueError, match="port 5600 on node 0"):
        _plan(_config({"llm": pd}))


def test_the_same_port_on_different_nodes_does_not_conflict():
    _plan(_config({"policy": _vllm(8000, "gpu", tensor_parallel_size=8), "judge": _vllm(8000, "aux")}))


def test_the_collectors_ports_are_held_on_the_driver_node():
    config = _config({"policy": _vllm(4318, "gpu", tensor_parallel_size=8)})
    config = config.model_copy(update={"otel": config.otel.model_copy(update={"enabled": True})})
    with pytest.raises(
        ValueError, match="the telemetry collector \\(OTLP HTTP\\) and 'policy' \\(port\\) both use port 4318"
    ):
        _plan(config)


def test_the_data_parallel_rpc_port_is_only_held_by_ranks_that_span_nodes():
    one_node = _plan(_config({"policy": _vllm(8000, "aux", tensor_parallel_size=2, number_of_instances=2)}))
    assert one_node.component("policy").ports == {"port": 8000}
    spanning = _plan(_config({"policy": _vllm(8000, "gpu", tensor_parallel_size=2, number_of_instances=8)}))
    assert spanning.component("policy").ports == {"port": 8000, "data_parallel_rpc_port": 13345}


def test_a_declared_port_field_must_be_an_integer_field():
    from nemo_gym.orchestration.services import BaseServiceConfig

    with pytest.raises(TypeError, match="port_fields names 'nope'"):

        class _Broken(BaseServiceConfig):
            port_fields = ("nope",)
