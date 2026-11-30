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
