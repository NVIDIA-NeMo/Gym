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
    assert by_path["llm/prefill"].nodes == [0] and by_path["llm/prefill"].component == "prefill"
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


# --- Packing by demand: services share a node, each with GPU ids of its own ------------------------------------


ONE_BIG_POOL = {"all": {"partition": "batch", "nodes": 3, "ntasks_per_node": 1, "gpus_per_node": 8}}


def test_two_services_that_fit_one_node_share_it_with_gpu_ids_of_their_own():
    config = _config(
        {"policy": _vllm(8000, tensor_parallel_size=4), "judge": _vllm(8100, tensor_parallel_size=2)}, ONE_BIG_POOL
    )
    plan = _plan(config)
    assert (plan.component("policy").nodes, plan.component("policy").gpus) == ([0], [0, 1, 2, 3])
    assert (plan.component("judge").nodes, plan.component("judge").gpus) == ([0], [4, 5])
    assert plan.idle_gpus == {0: 2, 1: 8, 2: 8}


def test_the_biggest_service_is_placed_first_whatever_the_declaration_order():
    config = _config(
        {"small": _vllm(8100, tensor_parallel_size=2), "big": _vllm(8000, tensor_parallel_size=8)}, ONE_BIG_POOL
    )
    plan = _plan(config)
    assert plan.component("big").nodes == [0] and plan.component("small").nodes == [1]
    assert [c.path for c in plan.components][:2] == ["small", "big"]


def test_a_service_that_needs_more_than_a_node_takes_whole_free_nodes_and_claims_every_gpu():
    config = _config(
        {
            "judge": _vllm(8100, tensor_parallel_size=2),
            "policy": _vllm(8000, tensor_parallel_size=8, pipeline_parallel_size=2),
        },
        ONE_BIG_POOL,
    )
    plan = _plan(config)
    assert (plan.component("policy").nodes, plan.component("policy").gpus) == ([0, 1], None)
    assert (plan.component("judge").nodes, plan.component("judge").gpus) == ([2], [0, 1])


def test_services_that_do_not_fit_together_fail_naming_the_free_gpus():
    config = _config(
        {
            "a": _vllm(8000, tensor_parallel_size=8, pipeline_parallel_size=2),
            "b": _vllm(8100, tensor_parallel_size=8),
            "c": _vllm(8200, tensor_parallel_size=8),
        },
        ONE_BIG_POOL,
    )
    with pytest.raises(
        ValueError, match=r"Service 'c' needs 8 GPUs.*Free GPUs per node: node 0: 0, node 1: 0, node 2: 0"
    ):
        _plan(config)


def test_a_pin_restricts_the_nodes_a_service_may_use():
    pools = {
        "main": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 8},
        "aux": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 8},
    }
    plan = _plan(
        _config(
            {"policy": _vllm(8000, tensor_parallel_size=2), "judge": _vllm(8100, "aux", tensor_parallel_size=2)}, pools
        )
    )
    assert plan.component("policy").nodes == [0] and plan.component("judge").nodes == [1]


def test_a_service_that_shares_its_node_sees_only_its_gpus_and_one_that_fills_it_sees_all():
    from nemo_gym.orchestration.services import walk_components

    config = _config(
        {
            "policy": _vllm(8000, tensor_parallel_size=4),
            "judge": _vllm(8100, tensor_parallel_size=2),
            "big": _vllm(8200, tensor_parallel_size=8),
        },
        ONE_BIG_POOL,
    )
    plan = _plan(config)
    env = {
        n: dict(walk_components(n, config.services[n]))[n].launch(plan.component(n), plan)[0].env
        for n in config.services
    }
    assert env["policy"] == {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}
    assert env["judge"] == {"CUDA_VISIBLE_DEVICES": "4,5"}
    assert env["big"] == {}


def test_a_user_set_cuda_visible_devices_wins():
    from nemo_gym.orchestration.services import walk_components

    config = _config(
        {"policy": {**_vllm(8000, tensor_parallel_size=4), "env": {"CUDA_VISIBLE_DEVICES": "lit:7"}}},
        ONE_BIG_POOL,
    )
    plan = _plan(config)
    (spec,) = dict(walk_components("policy", config.services["policy"]))["policy"].launch(
        plan.component("policy"), plan
    )
    assert spec.env == {"CUDA_VISIBLE_DEVICES": "7"}


def test_the_rendered_step_of_a_service_that_shares_its_node_restricts_its_gpus():
    from pathlib import Path

    from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script

    config = _config(
        {"policy": _vllm(8000, tensor_parallel_size=4), "judge": _vllm(8100, tensor_parallel_size=2)}, ONE_BIG_POOL
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], Path("/jobs/b"))
    assert "CUDA_VISIBLE_DEVICES=4,5 srun" in script and "CUDA_VISIBLE_DEVICES=0,1,2,3 srun" in script


def test_several_nodes_that_are_not_a_pool_are_named_by_an_exported_variable():
    from pathlib import Path

    from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script

    config = _config({"policy": _vllm(8000, tensor_parallel_size=8, pipeline_parallel_size=2)}, ONE_BIG_POOL)
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], Path("/jobs/b"))
    assert (
        'export GYM_NODES_POLICY="$(IFS=,; hosts=("${gym_nodes[0]}" "${gym_nodes[1]}"); echo "${hosts[*]}")"' in script
    )
    assert '--nodelist="${GYM_NODES_POLICY}" --nodes=2 --ntasks=2' in script


# --- The plan shown: dry run, job.sh comments and the job log --------------------------------------------------


def test_plan_lines_list_the_pools_the_components_and_the_idle_gpus():
    from nemo_gym.orchestration.planner import plan_lines

    config = _config(
        {"policy": _vllm(8000, tensor_parallel_size=4), "judge": _vllm(8100, tensor_parallel_size=2)}, ONE_BIG_POOL
    )
    assert plan_lines(_plan(config)) == [
        "pool all: nodes 0-2",
        "policy: nodes 0  gpus 0-3  ports port=8000",
        "judge: nodes 0  gpus 4-5  ports port=8100",
        "driver: nodes 0",
        "idle GPUs: node 0: 2, node 1: 8, node 2: 8",
    ]


def test_plan_lines_name_a_service_that_claims_every_gpu_and_compress_node_ranges():
    from nemo_gym.orchestration.planner import plan_lines

    config = _config({"policy": _vllm(8000, tensor_parallel_size=8, pipeline_parallel_size=2)}, ONE_BIG_POOL)
    lines = plan_lines(_plan(config))
    assert "policy: nodes 0-1  gpus all  ports port=8000" in lines


def test_plan_lines_with_hostnames_expand_each_node_for_the_job_log():
    from nemo_gym.orchestration.planner import plan_lines

    config = _config({"policy": _vllm(8000, tensor_parallel_size=8, pipeline_parallel_size=2)}, ONE_BIG_POOL)
    lines = plan_lines(_plan(config), hostnames=True)
    assert "policy: nodes ${gym_nodes[0]} ${gym_nodes[1]}  gpus all  ports port=8000" in lines


def test_the_job_script_carries_the_plan_as_comments_and_prints_it_with_hostnames_when_it_starts():
    from pathlib import Path

    from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script

    config = _config(
        {"policy": _vllm(8000, tensor_parallel_size=4), "judge": _vllm(8100, tensor_parallel_size=2)}, ONE_BIG_POOL
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], Path("/jobs/b"))
    assert "# Plan (node indexes of the allocation):\n#   pool all: nodes 0-2\n#   policy: nodes 0  gpus 0-3" in script
    assert 'echo "[gym] topology"' in script
    assert 'echo "[gym]   judge: nodes ${gym_nodes[0]}  gpus 4-5  ports port=8100"' in script
    assert script.index("# Gym exports") < script.index('echo "[gym] topology"') < script.index("export GYM_POOL_")


def test_a_dry_run_prints_the_plan_before_the_scripts(capsys):
    from nemo_gym.orchestration.executors.slurm.executor import SlurmExecutor

    config = _config({"policy": _vllm(8000, tensor_parallel_size=4)}, ONE_BIG_POOL)
    SlurmExecutor().run(config, dry_run=True)
    out = capsys.readouterr().out
    assert "[dry-run] plan (allocation node indexes):\n  pool all: nodes 0-2\n  policy: nodes 0  gpus 0-3" in out
    assert out.index("[dry-run] plan") < out.index("[dry-run] sbatch script")


FOUR_NODES = {"gpu": {"partition": "batch", "nodes": 4, "ntasks_per_node": 1, "gpus_per_node": 8}}
THREE_NODES = {"gpu": {"partition": "batch", "nodes": 3, "ntasks_per_node": 1, "gpus_per_node": 8}}


def test_tensor_parallel_groups_that_do_not_pack_into_a_node_take_a_node_each():
    # TP6 leaves two GPUs idle on a node: four groups need four nodes, not ceil(24 / 8) = 3.
    config = _config({"policy": _vllm(8000, tensor_parallel_size=6, pipeline_parallel_size=4)}, pools=FOUR_NODES)
    assert _plan(config).component("policy").nodes == [0, 1, 2, 3]
    three = {**FOUR_NODES, "gpu": {**FOUR_NODES["gpu"], "nodes": 3}}
    with pytest.raises(ValueError, match="needs 24 GPUs.*4 whole node"):
        _plan(_config({"policy": _vllm(8000, tensor_parallel_size=6, pipeline_parallel_size=4)}, pools=three))


def test_small_tensor_parallel_groups_share_nodes_when_they_fit():
    config = _config({"policy": _vllm(8000, tensor_parallel_size=3, pipeline_parallel_size=4)}, pools=FOUR_NODES)
    assert _plan(config).component("policy").nodes == [0, 1]


def test_data_parallel_replicas_spread_over_the_smallest_node_count_that_divides_them():
    # TP4 x 3 replicas: two nodes would hold three groups but not share them equally; three nodes do.
    config = _config({"policy": _vllm(8000, tensor_parallel_size=4, number_of_instances=3)}, pools=THREE_NODES)
    assert _plan(config).component("policy").nodes == [0, 1, 2]
    two = {"gpu": {**THREE_NODES["gpu"], "nodes": 2}}
    with pytest.raises(ValueError, match="evenly divisible"):
        _plan(_config({"policy": _vllm(8000, tensor_parallel_size=4, number_of_instances=3)}, pools=two))


def test_a_ray_serve_gateway_may_use_the_unused_data_parallel_rpc_port_for_its_api():
    gateway = _vllm(13345, tensor_parallel_size=8, pipeline_parallel_size=2, number_of_instances=2, use_ray_serve=True)
    assert _plan(_config({"policy": gateway}, pools=FOUR_NODES)).component("policy").nodes == [0, 1, 2, 3]


def test_ordinary_multi_node_data_parallel_still_rejects_a_port_clash_with_its_rpc_port():
    service = _vllm(13345, tensor_parallel_size=8, number_of_instances=2)
    with pytest.raises(ValueError, match="13345"):
        _plan(_config({"policy": service}, pools=FOUR_NODES))
