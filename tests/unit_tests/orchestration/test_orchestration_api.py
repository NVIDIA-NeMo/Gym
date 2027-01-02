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

import shlex

import pytest
from pydantic import ValidationError

from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.executors.kubernetes.script import _vllm_command
from nemo_gym.orchestration.executors.slurm.script import _build_vllm_command


COMPUTE = {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}}
COMPUTE_TWO = {
    "cluster_a": {"type": "slurm", "account": "my-account", "hostname": "foo"},
    "cluster_b": {"type": "slurm", "account": "my-account", "hostname": "bar"},
}

SERVICE = {"container": "gym:latest", "type": "vllm", "model": "org/model"}
DRIVER = {"container": "gym:latest", "benchmarks": {"gsm8k": {}}}
JOB = {"output_path": "/tmp/gym-jobs"}


def _config(**overrides):
    return {"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB, **overrides}


def test_typed_policy_switches_without_editing_the_benchmark() -> None:
    service = dict(
        SERVICE,
        reasoning_parser="parser",
        tool_call_parser="tool",
        enable_auto_tool_choice=True,
        max_model_len=8192,
        chat_template="/data/my template.jinja",
    )
    config = SubmitConfig.model_validate(_config(services={"svc": service}, driver=dict(DRIVER, policy_model="svc")))
    assert config.driver.policy_model_type == "vllm_model"
    served = config.services["svc"]
    assert served.health_check.timeout_seconds == 1800
    for args in (shlex.split(_build_vllm_command(served)), _vllm_command(served, 8000)):
        assert args.count("--enable-auto-tool-choice") == 1
        for flag, value in [
            ("--reasoning-parser", "parser"),
            ("--tool-call-parser", "tool"),
            ("--chat-template", "/data/my template.jinja"),
            ("--max-model-len", "8192"),
        ]:
            assert args[args.index(flag) + 1] == value
    endpoint = {"base_url": "https://example.com/v1", "model": "hosted", "api_key_env": "HOSTED_API_KEY"}
    hosted = SubmitConfig.model_validate(_config(services={}, driver=dict(DRIVER, remote_endpoint=endpoint)))
    assert hosted.driver.benchmarks["gsm8k"].run == {
        "policy_base_url": endpoint["base_url"],
        "policy_model_name": "hosted",
        "policy_api_key": "${oc.env:HOSTED_API_KEY}",
    }
    assert SubmitConfig.model_validate(hosted.model_dump()) == hosted


@pytest.mark.parametrize(
    "run",
    [
        {"policy_model.responses_api_models.vllm_model.uses_reasoning_parser": False},
        {"+policy_model.responses_api_models.vllm_model.uses_reasoning_parser": False},
        {"policy_model.responses_api_models.vllm_model.uses_reasoning_parser": "f"},
        {"policy_model.responses_api_models.vllm_model.uses_reasoning_parser": "n"},
        {"policy_model.responses_api_models.vllm_model.uses_reasoning_parser": "'false'"},
        {"policy_model.responses_api_models.vllm_model": {"uses_reasoning_parser": False}},
        {"policy_model.responses_api_models": {"vllm_model.uses_reasoning_parser": False}},
        {"policy_model.responses_api_models": {"vllm_model": {"uses_reasoning_parser": False}}},
        {"policy_model": {"responses_api_models.vllm_model.uses_reasoning_parser": False}},
        {"policy_model": {"responses_api_models.vllm_model": {"uses_reasoning_parser": False}}},
        {"policy_model": {"responses_api_models": {"vllm_model.uses_reasoning_parser": False}}},
        {"policy_model": {"responses_api_models": {"vllm_model": {"uses_reasoning_parser": "False"}}}},
    ],
)
def test_typed_parser_rejects_conflicting_run_overrides(run) -> None:
    service = dict(SERVICE, reasoning_parser="parser")
    driver = dict(DRIVER, policy_model="svc", benchmarks={"gsm8k": {"run": run}})
    with pytest.raises(ValidationError, match="gsm8k.*uses_reasoning_parser"):
        SubmitConfig.model_validate(_config(services={"svc": service}, driver=driver))


def test_typed_parser_accepts_consistent_run_overrides() -> None:
    service = dict(SERVICE, reasoning_parser="parser", health_check={"timeout_seconds": 901})
    run = {"policy_model.responses_api_models": {"vllm_model.uses_reasoning_parser": True}}
    driver = dict(DRIVER, policy_model="svc", benchmarks={"gsm8k": {"run": run}})
    config = SubmitConfig.model_validate(_config(services={"svc": service}, driver=driver))
    assert config.services["svc"].health_check.timeout_seconds == 901
    assert config.driver.benchmarks["gsm8k"].run["policy_model.responses_api_models"] == {
        "vllm_model.uses_reasoning_parser": True
    }


def test_typed_flags_reject_duplicate_and_negated_flags() -> None:
    service = dict(SERVICE, reasoning_parser="parser", tool_call_parser="tool", enable_auto_tool_choice=True)
    with pytest.raises(ValidationError, match="Remove --reasoning-parser"):
        SubmitConfig.model_validate(_config(services={"svc": dict(service, extra_args="--reasoning-parser=other")}))
    with pytest.raises(ValidationError, match="no-enable-auto-tool-choice"):
        SubmitConfig.model_validate(
            _config(services={"svc": dict(service, extra_args="--no-enable-auto-tool-choice")})
        )


def test_implicit_placement_single_compute():
    config = SubmitConfig.model_validate(_config())
    assert config.services["svc"].placement == "cluster"


def test_explicit_valid_placement():
    config = SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "placement": "cluster"}}))
    assert config.services["svc"].placement == "cluster"


def test_multiple_compute_raises():
    with pytest.raises(ValidationError, match="Multiple compute resources are not supported yet"):
        SubmitConfig.model_validate(_config(compute=COMPUTE_TWO))


def test_invalid_placement_raises():
    with pytest.raises(ValidationError, match="does not match any compute resource"):
        SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "placement": "nonexistent"}}))


def test_valid_policy_model():
    config = SubmitConfig.model_validate(_config(driver={**DRIVER, "policy_model": "svc"}))
    assert config.driver.policy_model == "svc"


def test_invalid_policy_model_raises():
    with pytest.raises(ValidationError, match="does not match any service"):
        SubmitConfig.model_validate(_config(driver={**DRIVER, "policy_model": "nonexistent"}))


def test_no_policy_model():
    config = SubmitConfig.model_validate(_config())
    assert config.driver.policy_model is None


def test_policy_model_injects_run_args():
    config = SubmitConfig.model_validate(_config(driver={**DRIVER, "policy_model": "svc"}))
    benchmark = config.driver.benchmarks["gsm8k"]
    assert benchmark.run["policy_base_url"] == "http://localhost:8000/v1"
    assert benchmark.run["policy_model_name"] == "org/model"
    assert benchmark.run["policy_api_key"] == "dummy"  # pragma: allowlist secret


def test_policy_model_injects_served_model_name_when_set():
    config = SubmitConfig.model_validate(
        _config(
            services={"svc": {**SERVICE, "served_model_name": "my-model"}},
            driver={**DRIVER, "policy_model": "svc"},
        )
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    assert benchmark.run["policy_model_name"] == "my-model"


def test_policy_model_conflict_raises():
    driver = {**DRIVER, "policy_model": "svc", "benchmarks": {"gsm8k": {"run": {"policy_base_url": "http://other"}}}}
    with pytest.raises(ValidationError, match="already sets"):
        SubmitConfig.model_validate(_config(driver=driver))


def test_service_env_accepted():
    config = SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "env": {"FOO": "lit:bar"}}}))
    assert config.services["svc"].env == {"FOO": "bar"}


def test_driver_env_accepted():
    config = SubmitConfig.model_validate(_config(driver={**DRIVER, "env": {"KEY": "lit:val"}}))
    assert config.driver.env == {"KEY": "val"}


def test_env_lit_prefix_strips_to_literal():
    config = SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "env": {"FOO": "lit:600"}}}))
    assert config.services["svc"].env == {"FOO": "600"}


def test_env_no_prefix_raises():
    with pytest.raises(ValidationError, match="must start with one of the prefixes"):
        SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "env": {"FOO": "bar"}}}))


def test_env_host_prefix_reads_submitting_env(monkeypatch):
    monkeypatch.setenv("MY_HOST_VAR", "host-value")
    config = SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "env": {"FOO": "host:MY_HOST_VAR"}}}))
    assert config.services["svc"].env == {"FOO": "host-value"}


def test_env_host_prefix_missing_var_raises(monkeypatch):
    monkeypatch.delenv("MY_MISSING_HOST_VAR", raising=False)
    with pytest.raises(ValidationError, match="MY_MISSING_HOST_VAR"):
        SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "env": {"FOO": "host:MY_MISSING_HOST_VAR"}}}))


def test_env_runtime_prefix_left_unresolved():
    config = SubmitConfig.model_validate(
        _config(services={"svc": {**SERVICE, "env": {"FOO": "runtime:NEL_INVOCATION_ID"}}})
    )
    assert config.services["svc"].env == {"FOO": "runtime:NEL_INVOCATION_ID"}


def test_env_host_prefix_invalid_var_name_raises():
    with pytest.raises(ValidationError, match="not a valid environment variable name"):
        SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "env": {"FOO": "host:1BAD"}}}))


def test_env_runtime_prefix_invalid_var_name_raises():
    with pytest.raises(ValidationError, match="not a valid environment variable name"):
        SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "env": {"FOO": "runtime:1BAD"}}}))


def test_driver_env_host_prefix_reads_submitting_env(monkeypatch):
    monkeypatch.setenv("MY_DRIVER_HOST_VAR", "driver-host-value")
    config = SubmitConfig.model_validate(_config(driver={**DRIVER, "env": {"KEY": "host:MY_DRIVER_HOST_VAR"}}))
    assert config.driver.env == {"KEY": "driver-host-value"}


def test_driver_env_runtime_prefix_left_unresolved():
    config = SubmitConfig.model_validate(_config(driver={**DRIVER, "env": {"KEY": "runtime:NEL_INVOCATION_ID"}}))
    assert config.driver.env == {"KEY": "runtime:NEL_INVOCATION_ID"}


def test_service_unknown_field_raises():
    with pytest.raises(ValidationError):
        SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "unknown_field": "x"}}))


# ---------------------------------------------------------------------------
# number_of_instances
# ---------------------------------------------------------------------------

_MULTI_SERVICE = {**SERVICE, "number_of_instances": 4}


def test_number_of_instances_accepted():
    config = SubmitConfig.model_validate(_config(services={"svc": _MULTI_SERVICE}))
    assert config.services["svc"].number_of_instances == 4


def test_number_of_instances_defaults_to_1():
    config = SubmitConfig.model_validate(_config())
    assert config.services["svc"].number_of_instances == 1


def test_number_of_instances_zero_raises():
    with pytest.raises(ValidationError):
        SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "number_of_instances": 0}}))


def test_distributed_backend_is_not_a_settable_field():
    # distributed_backend (ray vs single-node mp) is an internal implementation detail, fully
    # derived from node count / number_of_instances - not part of the public schema.
    with pytest.raises(ValidationError):
        SubmitConfig.model_validate(_config(services={"svc": {**SERVICE, "distributed_backend": {"type": "ray"}}}))


# ---------------------------------------------------------------------------
# multi-node (ray-backed) deployment
# ---------------------------------------------------------------------------

COMPUTE_MULTI_NODE = {
    "cluster": {
        "type": "slurm",
        "account": "my-account",
        "hostname": "foo",
        "node_pools": {"compute": {"partition": "batch", "nodes": 2, "gpus_per_node": 4}},
    }
}


def test_multi_node_single_instance_accepted():
    # Node count alone is enough to span a single instance's TP/PP footprint across nodes.
    config = SubmitConfig.model_validate(_config(compute=COMPUTE_MULTI_NODE))
    assert config.services["svc"].number_of_instances == 1


def test_multi_node_dp_evenly_divisible_accepted():
    # COMPUTE_MULTI_NODE has 2 nodes; 4 instances split evenly (2 per node).
    config = SubmitConfig.model_validate(
        _config(services={"svc": {**SERVICE, "number_of_instances": 4}}, compute=COMPUTE_MULTI_NODE)
    )
    assert config.services["svc"].number_of_instances == 4


def test_multi_node_dp_uneven_split_raises():
    with pytest.raises(ValidationError, match="evenly divisible"):
        SubmitConfig.model_validate(
            _config(services={"svc": {**SERVICE, "number_of_instances": 3}}, compute=COMPUTE_MULTI_NODE)
        )


# ---------------------------------------------------------------------------
# GPU footprint vs node pool capacity - multi-node
# ---------------------------------------------------------------------------


def test_multi_node_single_instance_footprint_exact_fit_accepted():
    # COMPUTE_MULTI_NODE has 2 nodes x 4 GPUs = 8 total; TP8 spans the whole allocation via ray.
    config = SubmitConfig.model_validate(
        _config(services={"svc": {**SERVICE, "tensor_parallel_size": 8}}, compute=COMPUTE_MULTI_NODE)
    )
    assert config.services["svc"].tensor_parallel_size == 8


def test_multi_node_single_instance_footprint_exceeds_total_raises():
    with pytest.raises(ValidationError, match="exceeds the total GPUs across all nodes"):
        SubmitConfig.model_validate(
            _config(services={"svc": {**SERVICE, "tensor_parallel_size": 9}}, compute=COMPUTE_MULTI_NODE)
        )


def test_multi_node_dp_per_node_footprint_exact_fit_accepted():
    # 4 instances / 2 nodes = 2 local replicas/node; TP2 x 2 local replicas = 4 GPUs, matches gpus_per_node.
    config = SubmitConfig.model_validate(
        _config(
            services={"svc": {**SERVICE, "tensor_parallel_size": 2, "number_of_instances": 4}},
            compute=COMPUTE_MULTI_NODE,
        )
    )
    assert config.services["svc"].number_of_instances == 4


def test_multi_node_dp_per_node_footprint_exceeds_raises():
    # 4 instances / 2 nodes = 2 local replicas/node; TP3 x 2 local replicas = 6 GPUs > gpus_per_node (4).
    with pytest.raises(ValidationError, match="exceeds a single node's gpus_per_node"):
        SubmitConfig.model_validate(
            _config(
                services={"svc": {**SERVICE, "tensor_parallel_size": 3, "number_of_instances": 4}},
                compute=COMPUTE_MULTI_NODE,
            )
        )


def test_multi_instance_per_instance_multi_node_tp_uses_ray_serve_gateway():
    # TP5 exceeds a single node's GPU count (4), forcing the Ray Serve gateway path automatically.
    with pytest.raises(ValidationError, match="exceeds the total GPUs across all nodes"):
        SubmitConfig.model_validate(
            _config(
                services={"svc": {**SERVICE, "tensor_parallel_size": 5, "number_of_instances": 2}},
                compute=COMPUTE_MULTI_NODE,
            )
        )


COMPUTE_4_NODES_8_GPUS = {
    "cluster": {
        "type": "slurm",
        "account": "my-account",
        "hostname": "foo",
        "node_pools": {"compute": {"partition": "batch", "nodes": 4, "gpus_per_node": 8}},
    }
}


def test_multi_instance_per_instance_multi_node_tp_accepted_when_footprint_fits():
    # TP8 x PP2 = 16 GPUs/instance spans nodes; 2 instances x 16 fits exactly in 4 nodes x 8 GPUs.
    config = SubmitConfig.model_validate(
        _config(
            services={
                "svc": {**SERVICE, "tensor_parallel_size": 8, "pipeline_parallel_size": 2, "number_of_instances": 2}
            },
            compute=COMPUTE_4_NODES_8_GPUS,
        )
    )
    assert config.services["svc"].number_of_instances == 2


COMPUTE_4_NODES_6_GPUS = {
    "cluster": {
        "type": "slurm",
        "account": "my-account",
        "hostname": "foo",
        "node_pools": {"compute": {"partition": "batch", "nodes": 4, "gpus_per_node": 6}},
    }
}


def test_multi_instance_per_instance_multi_node_tp_number_of_instances_need_not_divide_nodes():
    # 3 instances don't evenly divide 4 nodes - fine for the Ray Serve gateway path (opted in here).
    config = SubmitConfig.model_validate(
        _config(
            services={"svc": {**SERVICE, "tensor_parallel_size": 8, "number_of_instances": 3, "use_ray_serve": True}},
            compute=COMPUTE_4_NODES_6_GPUS,
        )
    )
    assert config.services["svc"].number_of_instances == 3


# ---------------------------------------------------------------------------
# use_ray_serve opt-in
# ---------------------------------------------------------------------------


def test_use_ray_serve_defaults_to_false():
    config = SubmitConfig.model_validate(_config())
    assert config.services["svc"].use_ray_serve is False


def test_use_ray_serve_opt_in_single_node_multi_instance_accepted():
    service = {**SERVICE, "number_of_instances": 4, "use_ray_serve": True}
    config = SubmitConfig.model_validate(_config(services={"svc": service}, compute=COMPUTE_8_GPUS_PER_NODE))
    assert config.services["svc"].use_ray_serve is True


def test_use_ray_serve_opt_in_does_not_require_gpus_per_node():
    service = {**SERVICE, "use_ray_serve": True}
    config = SubmitConfig.model_validate(_config(services={"svc": service}))
    assert config.services["svc"].use_ray_serve is True


# ---------------------------------------------------------------------------
# GPU footprint vs node pool capacity
# ---------------------------------------------------------------------------

COMPUTE_8_GPUS_PER_NODE = {
    "cluster": {
        "type": "slurm",
        "account": "my-account",
        "hostname": "foo",
        "node_pools": {"compute": {"partition": "batch", "gpus_per_node": 8}},
    }
}


def test_gpu_footprint_exact_fit_accepted():
    service = {**SERVICE, "tensor_parallel_size": 2, "number_of_instances": 4}
    config = SubmitConfig.model_validate(_config(services={"svc": service}, compute=COMPUTE_8_GPUS_PER_NODE))
    assert config.services["svc"].number_of_instances == 4


def test_gpu_footprint_exceeds_node_raises():
    service = {**SERVICE, "tensor_parallel_size": 2, "number_of_instances": 8}
    with pytest.raises(ValidationError, match="exceeds the node pool's gpus_per_node"):
        SubmitConfig.model_validate(_config(services={"svc": service}, compute=COMPUTE_8_GPUS_PER_NODE))


def test_gpu_footprint_underutilized_warns():
    service = {**SERVICE, "tensor_parallel_size": 2, "number_of_instances": 2}
    with pytest.warns(UserWarning, match="leaving 4 GPU"):
        config = SubmitConfig.model_validate(_config(services={"svc": service}, compute=COMPUTE_8_GPUS_PER_NODE))
    assert config.services["svc"].number_of_instances == 2


def test_gpu_footprint_no_node_pools_skips_validation():
    # Default COMPUTE fixture has no node_pools, so nothing to validate against.
    config = SubmitConfig.model_validate(_config(services={"svc": _MULTI_SERVICE}))
    assert config.services["svc"].number_of_instances == 4


# ---------------------------------------------------------------------------
# KubernetesComputeConfig
# ---------------------------------------------------------------------------

COMPUTE_K8S = {"cluster": {"type": "kubernetes", "namespace": "eng-test", "gpus_per_node": 8, "pvc_name": "workspace"}}


def test_kubernetes_compute_accepted():
    config = SubmitConfig.model_validate(_config(compute=COMPUTE_K8S))
    assert config.services["svc"].placement == "cluster"


def test_kubernetes_gpu_footprint_exact_fit_accepted():
    service = {**SERVICE, "tensor_parallel_size": 2, "number_of_instances": 4}
    config = SubmitConfig.model_validate(_config(services={"svc": service}, compute=COMPUTE_K8S))
    assert config.services["svc"].number_of_instances == 4


def test_kubernetes_gpu_footprint_exceeds_node_raises():
    service = {**SERVICE, "tensor_parallel_size": 2, "number_of_instances": 8}
    with pytest.raises(ValidationError, match="exceeds the node pool's gpus_per_node"):
        SubmitConfig.model_validate(_config(services={"svc": service}, compute=COMPUTE_K8S))


def test_kubernetes_node_pool_on_service_raises():
    # Kubernetes v1 has no named pools; a service pinned to one has nothing to match.
    service = {**SERVICE, "node_pool": "compute"}
    with pytest.raises(ValidationError, match="does not match any node pool"):
        SubmitConfig.model_validate(_config(services={"svc": service}, compute=COMPUTE_K8S))


def test_kubernetes_compute_discriminated_from_slurm():
    k8s_config = SubmitConfig.model_validate(_config(compute=COMPUTE_K8S))
    slurm_config = SubmitConfig.model_validate(_config())
    assert type(next(iter(k8s_config.compute.values()))).__name__ == "KubernetesComputeConfig"
    assert type(next(iter(slurm_config.compute.values()))).__name__ == "SlurmComputeConfig"


def test_kubernetes_unknown_type_rejected():
    with pytest.raises(ValidationError):
        SubmitConfig.model_validate(_config(compute={"cluster": {"type": "not-a-real-backend"}}))


def test_kubernetes_pvc_name_is_required():
    # The driver container's own volumeMounts always references the output volume
    # (kubernetes/script.py's build_job_manifest); without a pvc_name that volume is never
    # declared, and the pod is rejected outright by the API server. Fail at config-validation
    # time with a clear message instead.
    with pytest.raises(ValidationError, match="pvc_name"):
        SubmitConfig.model_validate(_config(compute={"cluster": {"type": "kubernetes", "namespace": "eng-test"}}))


# ---------------------------------------------------------------------------
# lustre_md_stats on Slurm compute
# ---------------------------------------------------------------------------


def test_lustre_md_stats_off_leaves_the_saved_config_as_before():
    config = SubmitConfig.model_validate(_config())
    assert config.compute["cluster"].lustre_md_stats is False
    assert config.model_dump(mode="json")["compute"] == {
        "cluster": {
            "type": "slurm",
            "account": "my-account",
            "hostname": "foo",
            "forward_env": [],
            "walltime": None,
            "node_pools": {},
            "extra_args": {},
        }
    }


def test_lustre_md_stats_on_is_saved_and_read_back():
    compute = {"cluster": {**COMPUTE["cluster"], "lustre_md_stats": True}}
    saved = SubmitConfig.model_validate(_config(compute=compute)).model_dump(mode="json")
    assert saved["compute"]["cluster"]["lustre_md_stats"] is True
    assert SubmitConfig.model_validate(saved).compute["cluster"].lustre_md_stats is True


def test_lustre_md_stats_on_kubernetes_is_refused():
    compute = {"cluster": {**COMPUTE_K8S["cluster"], "lustre_md_stats": True}}
    with pytest.raises(ValidationError, match=r"kubernetes\.lustre_md_stats\n  Extra inputs are not permitted"):
        SubmitConfig.model_validate(_config(compute=compute))


# ---------------------------------------------------------------------------
# env_file on Slurm compute
# ---------------------------------------------------------------------------


def test_env_file_is_saved_and_read_back():
    compute = {"cluster": {**COMPUTE["cluster"], "forward_env": ["JUDGE_API_KEY"], "env_file": "/shared/keys.env"}}
    saved = SubmitConfig.model_validate(_config(compute=compute)).model_dump(mode="json")
    assert saved["compute"]["cluster"]["env_file"] == "/shared/keys.env"
    assert SubmitConfig.model_validate(saved).compute["cluster"].env_file == "/shared/keys.env"


def test_env_file_without_forward_env_is_refused():
    # Only the forwarded names are re-read, so without any the file would change nothing.
    compute = {"cluster": {**COMPUTE["cluster"], "env_file": "/shared/keys.env"}}
    with pytest.raises(ValidationError, match="list them in forward_env"):
        SubmitConfig.model_validate(_config(compute=compute))


@pytest.mark.parametrize(
    "name",
    [
        "RANDOM",
        "SRANDOM",
        "OPTIND",
        "HISTCMD",
        "IFS",
        "PATH",
        "BASH_ENV",
        "SLURM_JOB_ID",
        "_gym_env_file",
        "_gym_env_line",
        "_gym_env_name",
        "_gym_env_value",
        "_gym_env_read",
        "_gym_env_nocase",
        "_gym_env_trace",
    ],
)
def test_env_file_refuses_names_bash_slurm_or_the_job_script_use(name):
    # Bash evaluates some of these on assignment, and the reader's own names would log a value.
    compute = {"cluster": {**COMPUTE["cluster"], "forward_env": ["JUDGE_API_KEY", name]}}
    assert name in SubmitConfig.model_validate(_config(compute=compute)).compute["cluster"].forward_env
    compute["cluster"]["env_file"] = "/shared/keys.env"
    with pytest.raises(ValidationError, match=rf"env_file cannot re-read {name}: Bash, Slurm or the job script"):
        SubmitConfig.model_validate(_config(compute=compute))


@pytest.mark.parametrize("path", ["keys.env", "~/keys.env"])
def test_env_file_must_be_an_absolute_path(path):
    compute = {"cluster": {**COMPUTE["cluster"], "forward_env": ["JUDGE_API_KEY"], "env_file": path}}
    with pytest.raises(ValidationError, match="absolute path on the cluster"):
        SubmitConfig.model_validate(_config(compute=compute))


# ---------------------------------------------------------------------------
# resumable / ResumeConfig
# ---------------------------------------------------------------------------


def test_resumable_defaults_to_false():
    config = SubmitConfig.model_validate(_config())
    benchmark = config.driver.benchmarks["gsm8k"]
    assert benchmark.resumable is False
    assert benchmark.resume_config is None


def test_resumable_true_uses_resume_config_defaults():
    driver = {**DRIVER, "benchmarks": {"gsm8k": {"resumable": True}}}
    config = SubmitConfig.model_validate(_config(driver=driver))
    resume = config.driver.benchmarks["gsm8k"].resume_config
    assert resume.max_retries == 3
    assert resume.max_walltime is None


def test_resumable_object_overrides_defaults():
    driver = {**DRIVER, "benchmarks": {"gsm8k": {"resumable": {"max_retries": 7, "max_walltime": "48:00:00"}}}}
    config = SubmitConfig.model_validate(_config(driver=driver))
    resume = config.driver.benchmarks["gsm8k"].resume_config
    assert resume.max_retries == 7
    assert resume.max_walltime == "48:00:00"


@pytest.mark.parametrize("resumable", [True, {"max_retries": 5}])
def test_resumable_is_rejected_on_command_benchmarks(resumable):
    driver = {**DRIVER, "benchmarks": {"gsm8k": {"command": "bash run.sh", "resumable": resumable}}}
    with pytest.raises(ValidationError, match="both `command` and `resumable`"):
        SubmitConfig.model_validate(_config(driver=driver))


def test_command_benchmark_without_resumable_is_accepted():
    driver = {**DRIVER, "benchmarks": {"gsm8k": {"command": "bash run.sh", "resumable": False}}}
    config = SubmitConfig.model_validate(_config(driver=driver))
    assert config.driver.benchmarks["gsm8k"].resume_config is None


@pytest.mark.parametrize("tier", ["prefill", "decode"])
@pytest.mark.parametrize("policy_type", [None, "openai_model", ""])
def test_disaggregated_reasoning_parser_wires_and_validates_policy(tier, policy_type) -> None:
    service = {
        "type": "vllm_pd",
        "container": "gym:latest",
        "model": "org/model",
        "prefill": {"node_pool": "prefill"},
        "decode": {"node_pool": "decode"},
    }
    service[tier]["reasoning_parser"] = "parser"
    compute = {
        "cluster": {
            "type": "slurm",
            "account": "acct",
            "node_pools": {
                "prefill": {"partition": "batch"},
                "decode": {"partition": "batch"},
            },
        }
    }
    driver = dict(DRIVER, policy_model="svc")
    if policy_type is not None:
        driver["policy_model_type"] = policy_type
    config = SubmitConfig.model_validate(_config(services={"svc": service}, compute=compute, driver=driver))
    assert config.driver.policy_model_type == ("vllm_model" if policy_type is None else policy_type)
    driver["benchmarks"] = {
        "gsm8k": {
            "run": {
                "policy_model.responses_api_models.vllm_model.uses_reasoning_parser": False,
            }
        }
    }
    with pytest.raises(ValidationError, match="gsm8k.*uses_reasoning_parser"):
        SubmitConfig.model_validate(_config(services={"svc": service}, compute=compute, driver=driver))


@pytest.mark.parametrize("policy_type", ["openai_model", ""])
def test_reasoning_parser_preserves_explicit_policy_model_type(policy_type) -> None:
    config = SubmitConfig.model_validate(
        _config(
            services={"svc": dict(SERVICE, reasoning_parser="parser")},
            driver=dict(DRIVER, policy_model="svc", policy_model_type=policy_type),
        )
    )
    assert config.driver.policy_model_type == policy_type


def test_hosted_and_served_policy_are_mutually_exclusive() -> None:
    endpoint = {"base_url": "https://example.com/v1", "model": "hosted", "api_key_env": "HOSTED_API_KEY"}
    with pytest.raises(ValidationError, match="Choose either driver.remote_endpoint or driver.policy_model"):
        SubmitConfig.model_validate(_config(driver=dict(DRIVER, policy_model="svc", remote_endpoint=endpoint)))


@pytest.mark.parametrize("parser", [{}, {"tool_call_parser": "tool"}, {"extra_args": "--tool-call-parser tool"}])
def test_auto_tool_choice_requires_a_typed_or_raw_tool_parser(parser) -> None:
    from nemo_gym.orchestration.api import VllmServiceConfig

    service = dict(SERVICE, enable_auto_tool_choice=True, **parser)
    if not parser:
        with pytest.raises(ValidationError, match="enable_auto_tool_choice requires tool_call_parser"):
            VllmServiceConfig.model_validate(service)
    else:
        assert VllmServiceConfig.model_validate(service).enable_auto_tool_choice is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"base_url": "ftp://example.com/v1"},
        {"base_url": "https://invalid-user@example.invalid/v1"},
        {"base_url": "https://example.com/v1?key=value"},
        {"base_url": "https://example.com/v1#fragment"},
        {"base_url": "https://example.com/a path"},
        {"api_key_env": ""},
        {"api_key_env": "1KEY"},
        {"api_key_env": "KEY-NAME"},
    ],
)
def test_hosted_endpoint_rejects_invalid_url_and_key_reference(overrides) -> None:
    from nemo_gym.orchestration.api import RemoteEndpointConfig

    with pytest.raises(ValidationError):
        RemoteEndpointConfig.model_validate(
            {
                "base_url": "https://example.com/v1",
                "model": "hosted",
                "api_key_env": "HOSTED_API_KEY",
                **overrides,
            }
        )
