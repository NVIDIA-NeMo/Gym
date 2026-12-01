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
"""A service that runs as several independent copies, with or without a front."""

import warnings
from pathlib import Path

import pytest
from pydantic import ValidationError

from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.deprecations import translate_deprecated
from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script
from nemo_gym.orchestration.planner import plan_slurm
from nemo_gym.orchestration.services import walk_components


FOUR_NODES = {"gpu": {"partition": "batch", "nodes": 4, "ntasks_per_node": 1, "gpus_per_node": 8}}


def _vllm(**extra):
    return {"type": "vllm", "container": "img", "model": "/ckpt", "tensor_parallel_size": 8, **extra}


def _config(services, pools=FOUR_NODES, run=None):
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
    return plan_slurm(config, config.compute["hsg"])


def _script(config):
    return build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], Path("/jobs/b"))


def test_a_routed_service_is_its_copies_and_nothing_runs_as_the_service_itself():
    config = _config({"policy": _vllm(route={"copies": 3, "front": "none"})})
    assert [path for path, _ in walk_components("policy", config.services["policy"])] == [
        "policy/0",
        "policy/1",
        "policy/2",
    ]
    assert list(config.deployed_services) == ["policy-0", "policy-1", "policy-2"]


def test_copies_are_placed_independently_each_with_its_own_gpus():
    config = _config({"policy": _vllm(tensor_parallel_size=4, route={"copies": 3, "front": "none"})})
    plan = _plan(config)
    placed = [(plan.component(f"policy/{i}").nodes, plan.component(f"policy/{i}").gpus) for i in range(3)]
    assert placed == [([0], [0, 1, 2, 3]), ([0], [4, 5, 6, 7]), ([1], [0, 1, 2, 3])]
    assert [plan.component(f"policy/{i}").copy_index for i in range(3)] == [0, 1, 2]


def test_copies_on_one_node_get_the_next_free_ports_and_copies_on_other_nodes_keep_theirs():
    config = _config({"policy": _vllm(tensor_parallel_size=4, route={"copies": 3, "front": "none"})})
    plan = _plan(config)
    assert [plan.component(f"policy/{i}").ports["port"] for i in range(3)] == [8000, 8001, 8000]


def test_a_copy_starts_on_the_port_the_plan_gave_it():
    config = _config({"policy": _vllm(tensor_parallel_size=4, route={"copies": 2, "front": "none"})})
    script = _script(config)
    assert "vllm serve /ckpt --port 8000 " in script and "vllm serve /ckpt --port 8001 " in script
    assert "Waiting for policy-1 at http://localhost:8001" in script
    assert "CUDA_VISIBLE_DEVICES=4,5,6,7 srun" in script


def test_a_front_that_is_none_exposes_one_url_per_copy_and_no_single_host():
    config = _config(
        {"policy": _vllm(route={"copies": 2, "front": "none"})},
        run={"policy_model": {"responses_api_models": {"vllm_model": "service:policy"}}},
    )
    base_url = config.driver.benchmarks["b"].run["policy_model"]["responses_api_models"]["vllm_model"]["base_url"]
    assert base_url == [f"http://${{oc.env:GYM_SERVICE_POLICY_{i}_HOST}}:8000/v1" for i in range(2)]
    assert config.driver.benchmarks["b"].policy_model_type == "vllm_model"
    with pytest.raises(ValidationError, match="'policy' has no front, so it has no single host"):
        _config(
            {"policy": _vllm(route={"copies": 2, "front": "none"})},
            run={"policy_model": {}, "h": "service:policy.host"},
        )


def test_the_implicit_openai_model_cannot_take_the_urls_of_copies():
    with pytest.raises(ValidationError, match=r"has 2 URLs, and openai_model\.openai_base_url takes one"):
        _config(
            {"policy": _vllm(route={"copies": 2, "front": "none"})},
            run={"policy_model": {"responses_api_models": {"openai_model": "service:policy"}}},
        )


def test_an_haproxy_front_is_a_zero_gpu_component_on_the_driver_node_with_the_services_port():
    config = _config({"policy": _vllm(route={"copies": 2, "front": {"kind": "haproxy", "container": "haproxy:3"}})})
    plan = _plan(config)
    front = plan.component("policy/front")
    assert (front.nodes, front.gpu_count, front.ports) == ([0], 0, {"port": 8000})
    # The copy on the front's node moves around the front's port.
    assert plan.component("policy/0").ports["port"] == 8001


def test_the_front_url_is_the_service_url_and_the_front_balances_over_the_copies():
    config = _config(
        {"policy": _vllm(route={"copies": 2, "front": {"kind": "haproxy", "container": "haproxy:3"}})},
        run={"policy_model": {"responses_api_models": {"openai_model": "service:policy"}}},
    )
    run = config.driver.benchmarks["b"].run["policy_model"]["responses_api_models"]["openai_model"]
    assert run["openai_base_url"] == "http://${oc.env:GYM_SERVICE_POLICY_FRONT_HOST}:8000/v1"
    step = _script(config).split("# service: policy-front\n")[1].split("\n\n")[0]
    assert "--container-image=haproxy:3" in step
    assert "balance roundrobin" in step and "bind *:8000" in step
    assert "server copy0 ${gym_nodes[0]}:8001 check" in step
    assert "server copy1 ${gym_nodes[1]}:8000 check" in step


def test_a_front_other_than_none_needs_its_own_settings():
    with pytest.raises(ValidationError, match="container"):
        _config({"policy": _vllm(route={"copies": 2, "front": "haproxy"})})


def test_a_prefill_decode_router_addresses_the_copies_of_a_tier_and_the_front_of_another():
    pd = {
        "type": "vllm_pd",
        "container": "img",
        "model": "/ckpt",
        "prefill": {"tensor_parallel_size": 8, "route": {"copies": 2, "front": "none"}},
        "decode": {
            "tensor_parallel_size": 8,
            "route": {"copies": 2, "front": {"kind": "haproxy", "container": "haproxy:3"}},
        },
    }
    config = _config({"llm": pd})
    plan = _plan(config)
    router = _script(config).split("# service: llm\n")[1].split("\n\n")[0]
    assert f'--prefill "http://${{gym_nodes[{plan.component("llm/prefill/0").nodes[0]}]}}:8001"' in router
    assert f'--prefill "http://${{gym_nodes[{plan.component("llm/prefill/1").nodes[0]}]}}:8001"' in router
    assert router.count('--decode "') == 1
    assert f'--decode "http://${{gym_nodes[0]}}:{plan.component("llm/decode/front").ports["port"]}"' in router


def test_a_tier_copy_keeps_its_own_nixl_port():
    pd = {
        "type": "vllm_pd",
        "container": "img",
        "model": "/ckpt",
        "prefill": {"tensor_parallel_size": 2, "route": {"copies": 2, "front": "none"}},
        "decode": {"tensor_parallel_size": 2},
    }
    plan = _plan(_config({"llm": pd}))
    assert plan.component("llm/prefill/0").ports["nixl_side_channel_port"] == 5600
    assert plan.component("llm/prefill/1").ports["nixl_side_channel_port"] == 5602


def test_route_is_refused_on_kubernetes():
    with pytest.raises(ValidationError, match="only supported on Slurm"):
        SubmitConfig.model_validate(
            {
                "services": {"policy": _vllm(route={"copies": 2, "front": "none"})},
                "compute": {"k": {"type": "kubernetes", "namespace": "n", "pvc_name": "p"}},
                "driver": {"container": "g", "benchmarks": {"b": {"run": {"policy_model": {}}}}},
                "job": {"output_path": "/jobs"},
            }
        )


# --- server_per_node is translated to route ----------------------------------------------------------------------


def _raw(services, pools=FOUR_NODES):
    return {
        "services": services,
        "compute": {"hsg": {"type": "slurm", "account": "a", "node_pools": pools}},
        "driver": {"container": "g", "benchmarks": {"b": {"run": {"policy_model": {}}}}},
        "job": {"output_path": "/jobs"},
    }


def test_server_per_node_becomes_one_copy_per_node_of_the_pool():
    raw = _raw({"policy": _vllm(node_pool="gpu", server_per_node=True)})
    translated, notices = translate_deprecated(raw)
    assert translated["services"]["policy"]["route"] == {"copies": 4, "front": "none"}
    assert "server_per_node" not in translated["services"]["policy"]
    assert "route: {copies: 4, front: none}" in notices[0] and "0.11.0" in notices[0]
    assert "server_per_node" in raw["services"]["policy"]


def test_server_per_node_on_a_prefill_decode_service_routes_each_tier_by_its_pool():
    pools = {
        "prefill": {"partition": "b", "nodes": 4, "gpus_per_node": 8},
        "decode": {"partition": "b", "nodes": 2, "gpus_per_node": 8},
    }
    pd = {
        "type": "vllm_pd",
        "container": "img",
        "model": "/ckpt",
        "server_per_node": True,
        "prefill": {"node_pool": "prefill", "tensor_parallel_size": 8},
        "decode": {"node_pool": "decode", "tensor_parallel_size": 8},
    }
    translated, _ = translate_deprecated(_raw({"llm": pd}, pools))
    llm = translated["services"]["llm"]
    assert "server_per_node" not in llm
    assert llm["prefill"]["route"] == {"copies": 4, "front": "none"}
    assert llm["decode"]["route"] == {"copies": 2, "front": "none"}


def test_the_notice_says_when_a_server_does_not_fill_its_node():
    _, notices = translate_deprecated(
        _raw({"policy": _vllm(node_pool="gpu", tensor_parallel_size=2, server_per_node=True)})
    )
    assert "may share a node with other copies" in notices[0]


def test_server_per_node_false_is_dropped_and_an_unknown_pool_is_refused():
    translated, _ = translate_deprecated(_raw({"policy": _vllm(server_per_node=False)}))
    assert "route" not in translated["services"]["policy"]
    with pytest.raises(ValueError, match="not one of the compute's node pools"):
        translate_deprecated(_raw({"policy": _vllm(server_per_node=True)}))


def test_a_config_with_server_per_node_validates_with_a_warning_and_plans_like_route():
    with pytest.warns(UserWarning, match="`server_per_node` is deprecated"):
        config = _config({"policy": _vllm(node_pool="gpu", server_per_node=True)})
    plan = _plan(config)
    assert [plan.component(f"policy/{i}").nodes for i in range(4)] == [[0], [1], [2], [3]]


def test_a_saved_config_with_server_per_node_is_translated_without_a_warning():
    raw = _raw({"policy": _vllm(node_pool="gpu", server_per_node=True)})
    from nemo_gym.orchestration.config_base import SAVED_CONFIG

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*so submit bound the only model service")
        config = SubmitConfig.model_validate(raw, context={SAVED_CONFIG: True})
    assert config.services["policy"].route.copies == 4
