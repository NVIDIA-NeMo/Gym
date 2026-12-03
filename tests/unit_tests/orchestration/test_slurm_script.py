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

import ast
import base64
import contextlib
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf

from nemo_gym.orchestration.api import NodePool, SubmitConfig
from nemo_gym.orchestration.config_base import SAVED_CONFIG
from nemo_gym.orchestration.executors.otel import COLLECTOR_SERVICE_NAME
from nemo_gym.orchestration.executors.script_templates import (
    RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT_S,
    render_driver_entrypoint,
    render_gym_cmd,
)
from nemo_gym.orchestration.executors.slurm.resume_script import render_resume_epilogue
from nemo_gym.orchestration.executors.slurm.script import (
    _node_totals,
    _render_directives,
    _render_pool_directives,
    _render_service_command,
    _resolve_env,
    _with_default_capture_dir,
    _with_resume_flag,
    build_sbatch_script,
    planned_log_sources,
)
from nemo_gym.orchestration.executors.utils import flatten_run_args as _flatten_run_args
from nemo_gym.orchestration.plan import Plan, PlannedComponent
from nemo_gym.orchestration.planner import plan_slurm
from nemo_gym.orchestration.services import (
    _RAY_SERVE_GATEWAY_SOURCE_PATH,
    DeclarativeServiceConfig,
    RayServiceConfig,
    VllmPDTierConfig,
)


# ---------------------------------------------------------------------------
# flatten_run_args
# ---------------------------------------------------------------------------


def _policy_run(service: str = "policy") -> dict:
    return {"policy_model": {"responses_api_models": {"openai_model": f"service:{service}"}}}


def test_scalar_values():
    assert _flatten_run_args({"temperature": 0.05, "top_p": 0.9}) == [
        "+temperature=0.05",
        "+top_p=0.9",
    ]


def test_nested_dict():
    assert _flatten_run_args({"responses_create_params": {"max_concurrent": 92, "temperature": 0.05}}) == [
        "+responses_create_params.max_concurrent=92",
        "+responses_create_params.temperature=0.05",
    ]


def test_list_value():
    assert _flatten_run_args({"config_paths": ["benchmarks/gsm8k/config.yaml", "benchmarks/foo/config.yaml"]}) == [
        "'+config_paths=[benchmarks/gsm8k/config.yaml,benchmarks/foo/config.yaml]'",
    ]


def test_list_of_mappings_is_written_in_hydra_syntax():
    stages = [{"num_tasks": 4}, {"num_tasks": 24, "name": "full run"}]
    (arg,) = _flatten_run_args({"run": stages})
    (token,) = shlex.split(arg)
    assert token.startswith("+run=[{num_tasks: 4},{num_tasks: 24")
    assert OverridesParser.create().parse_overrides([token])[0].value() == stages


@pytest.mark.parametrize(
    "stages",
    [
        [{"num_tasks": 4, "name": "1"}, {"num_tasks": 24, "name": "a,b"}],
        [{"waivable": [None, True], "limits": {"max": 2}}],
        [[1, None], ["a b"]],
        [["", "a"], ["C:\\dir\\"]],
        [{"suffix": ""}],
    ],
    ids=[
        "strings-hydra-would-retype",
        "nested-list-and-mapping",
        "list-of-lists",
        "empty-and-backslash",
        "empty-value",
    ],
)
def test_nested_run_values_reach_hydra_unchanged(stages):
    (arg,) = _flatten_run_args({"run": stages})
    (token,) = shlex.split(arg)
    assert OverridesParser.create().parse_overrides([token])[0].value() == stages


@pytest.mark.parametrize("key", ["a=b", "null", "true", "1"])
def test_a_mapping_key_hydra_would_change_is_rejected(key):
    with pytest.raises(ValueError, match="cannot be written as a Hydra override value"):
        _flatten_run_args({"run": [{key: 1}]})


def test_empty():
    assert _flatten_run_args({}) == []


def test_a_run_task_id_list_reaches_the_collection_config_as_the_same_ids():
    # A submit's `run: {task_ids: [...]}` runs only those tasks; Hydra reads an unquoted `7` as a number.
    from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig

    [arg] = _flatten_run_args({"task_ids": ["django__django-11099", "7", "org/repo.2"]})
    override = OverridesParser.create().parse_overrides([shlex.split(arg)[0]])[0]
    config = RolloutCollectionConfig(
        input_jsonl_fpath="in.jsonl", output_jsonl_fpath="out.jsonl", task_ids=override.value()
    )

    assert [str(task_id) for task_id in config.task_ids] == ["django__django-11099", "7", "org/repo.2"]


def test_value_with_spaces_is_quoted():
    assert _flatten_run_args({"name": "my model"}) == ["'+name=my model'"]


def test_deeply_nested():
    assert _flatten_run_args({"a": {"b": {"c": 1}}}) == ["+a.b.c=1"]


def test_none_value_is_written_as_hydra_null():
    (token,) = _flatten_run_args({"a": {"b": None}})
    assert token == "+a.b=null"
    override = OverridesParser.create().parse_overrides([token])[0]
    assert override.key_or_group == "a.b"
    assert override.value() is None


# ---------------------------------------------------------------------------
# _render_pool_directives
# ---------------------------------------------------------------------------


def test_render_pool_directives_basic(pool):
    lines = _render_pool_directives({"main": pool})
    assert "#SBATCH --partition=batch" in lines
    assert "#SBATCH --nodes=1" in lines
    assert "#SBATCH --ntasks-per-node=4" in lines


def test_render_pool_directives_gpus(pool):
    pool.gpus_per_node = 4
    lines = _render_pool_directives({"main": pool})
    assert "#SBATCH --gpus-per-node=4" in lines


def test_render_pool_directives_extra_args(pool):
    pool.extra_args["gres"] = "shard:8"
    lines = _render_pool_directives({"main": pool})
    assert "#SBATCH --gres=shard:8" in lines


def test_pools_ask_for_the_sum_of_their_nodes_once(pool):
    # One #SBATCH --nodes for the allocation, not one per pool. Emitting them per
    # pool made every pool but the last a no-op while the rest of the executor
    # sized itself on the sum, so a two-pool job asked for one pool's nodes.
    aux = NodePool(partition="batch", nodes=3, ntasks_per_node=4)
    lines = _render_pool_directives({"main": pool, "aux": aux})
    assert [line for line in lines if line.startswith("#SBATCH --nodes")] == ["#SBATCH --nodes=4"]


def test_pools_that_disagree_on_a_whole_allocation_directive_are_refused(pool):
    other = NodePool(partition="interactive", nodes=1, ntasks_per_node=4)
    with pytest.raises(ValueError, match="disagree on partition"):
        _render_pool_directives({"main": pool, "other": other})


def test_pools_that_disagree_on_extra_args_are_refused(pool):
    pool.extra_args["gres"] = "shard:8"
    other = NodePool(partition="batch", nodes=1, ntasks_per_node=4, extra_args={"gres": "shard:4"})
    with pytest.raises(ValueError, match="conflicts with another pool"):
        _render_pool_directives({"main": pool, "other": other})


# ---------------------------------------------------------------------------
# _render_directives
# ---------------------------------------------------------------------------


def test_render_directives_job_name(compute, bench_dir):
    out = _render_directives(compute, bench_dir, "gsm8k")
    assert "#SBATCH --job-name=gym-gsm8k" in out


def test_render_directives_account(compute, bench_dir):
    out = _render_directives(compute, bench_dir, "gsm8k")
    assert "#SBATCH --account=my-account" in out


def test_render_directives_walltime(compute, bench_dir):
    compute.walltime = "01:00:00"
    out = _render_directives(compute, bench_dir, "gsm8k")
    assert "#SBATCH --time=01:00:00" in out


def test_render_directives_no_walltime(compute, bench_dir):
    compute.walltime = None
    out = _render_directives(compute, bench_dir, "gsm8k")
    assert "--time" not in out


def test_render_directives_chdir(compute, bench_dir):
    out = _render_directives(compute, bench_dir, "gsm8k")
    assert f"#SBATCH --chdir={bench_dir}" in out


# ---------------------------------------------------------------------------
# _render_service_command
# ---------------------------------------------------------------------------


def test_render_service_command_contains_srun():
    out = _render_service_command("vllm_model", "vllm:latest", "vllm serve model")
    assert "srun --overlap --no-container-mount-home" in out
    assert "--container-image=vllm:latest" in out
    assert "vllm serve model" in out
    assert out.endswith("VLLM_MODEL_PID=$!")


def test_render_service_command_backgrounded():
    out = _render_service_command("vllm_model", "vllm:latest", "vllm serve model")
    assert "& " in out or out.split("\n")[1].endswith(" &")


def test_render_service_command_log_file():
    out = _render_service_command("my_service", "img:latest", "cmd")
    assert "--output=logs/my_service-$SLURM_JOB_ID.log" in out


def _launch(service, *, nodes=1, gpus_per_node=None, pool=None, name="svc"):
    """The launch specs of a component placed on `nodes` nodes, without placing anything else."""
    planned = PlannedComponent(
        path=name, service=name, nodes=list(range(nodes)), pool=pool, gpus_per_node=gpus_per_node
    )
    plan = Plan(components=[planned], pools={pool: planned.nodes} if pool else {})
    return service.launch(planned, plan)


def _command(service, *, nodes=1, gpus_per_node=None, pool=None):
    """The command a vLLM service's launch builds when it runs on `nodes` nodes."""
    return _launch(service, nodes=nodes, gpus_per_node=gpus_per_node, pool=pool)[0].processes[0].command


def _ray_commands(service, *, pools=None, name="ray"):
    """The head command and the worker commands (by step name) a ray service launches with the head on node 0."""
    planned = PlannedComponent(path=name, service=name, nodes=[0])
    specs = service.launch(planned, Plan(components=[planned], pools=pools or {}))
    return specs[0].processes[0].command, {spec.name: spec.processes[0].command for spec in specs[1:]}


def _with_ray_serve(service):
    return service.model_copy(update={"use_ray_serve": True})


# ---------------------------------------------------------------------------
# _build_vllm_command
# ---------------------------------------------------------------------------


def test_build_vllm_command_basic(vllm_service):
    cmd = _command(vllm_service)
    assert "vllm serve" in cmd
    assert "--port 8000" in cmd
    assert "--tensor-parallel-size 1" in cmd


def test_build_vllm_command_trust_remote_code(vllm_service):
    vllm_service.trust_remote_code = True
    cmd = _command(vllm_service)
    assert "--trust-remote-code" in cmd


def test_build_vllm_command_no_trust_remote_code_by_default(vllm_service):
    cmd = _command(vllm_service)
    assert "--trust-remote-code" not in cmd


def test_build_vllm_command_multi_instance():
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        number_of_instances=4,
    )
    cmd = _command(service)
    assert "--data-parallel-size 4" in cmd


def test_multi_node_dp_worker_drops_the_traces_endpoint_the_head_keeps():
    """Request spans come from the head's API server; a headless worker has no collector on its node."""
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        number_of_instances=4,
        extra_args="--otlp-traces-endpoint http://localhost:4318/v1/traces --max-model-len 8192",
    )
    cmd = _command(service, nodes=2)
    head, worker = cmd.split("else", 1)
    assert "--otlp-traces-endpoint http://localhost:4318/v1/traces" in head
    assert "--otlp-traces-endpoint" not in worker
    assert "--max-model-len 8192" in worker


def test_build_vllm_command_single_instance_omits_dp_flag(vllm_service):
    cmd = _command(vllm_service)
    assert "--data-parallel-size" not in cmd


def test_build_vllm_command_pipeline_parallel():
    service = VllmServiceConfig(type="vllm", container="vllm:latest", model="org/model", pipeline_parallel_size=2)
    cmd = _command(service)
    assert "--pipeline-parallel-size 2" in cmd


def test_build_vllm_command_pipeline_parallel_1_omits_flag(vllm_service):
    cmd = _command(vllm_service)
    assert "--pipeline-parallel-size" not in cmd


def test_build_vllm_command_extra_args():
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        extra_args="--max-model-len 8192",
    )
    cmd = _command(service)
    assert "--max-model-len 8192" in cmd


def test_build_vllm_command_no_extra_args_by_default(vllm_service):
    cmd = _command(vllm_service)
    assert cmd.endswith("--tensor-parallel-size 1")


def test_build_vllm_command_served_model_name():
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="/checkpoint",
        served_model_name="super-bf16",
    )
    cmd = _command(service)
    assert "--served-model-name super-bf16" in cmd


def test_build_vllm_command_no_served_model_name_by_default(vllm_service):
    cmd = _command(vllm_service)
    assert "--served-model-name" not in cmd


def test_build_vllm_command_served_model_name_quoted_if_needed():
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="/checkpoint",
        served_model_name="name with spaces",
    )
    cmd = _command(service)
    assert "--served-model-name 'name with spaces'" in cmd


# ---------------------------------------------------------------------------
# _build_vllm_ray_command - single instance, TP/PP spans nodes (uses Ray core)
# ---------------------------------------------------------------------------


def test_build_vllm_ray_command_uses_ray_distributed_executor(vllm_service):
    cmd = _command(vllm_service, nodes=2)
    assert "--distributed-executor-backend ray" in cmd
    assert "vllm serve" in cmd


def test_build_vllm_ray_command_wraps_in_symmetric_run(vllm_service):
    cmd = _command(vllm_service, nodes=2)
    assert "ray symmetric-run" in cmd
    assert "--min-nodes 2" in cmd
    assert '--address "$RAY_HEAD_NODE_IP"' in cmd


def test_build_vllm_ray_command_not_ray_serve_library():
    # Sanity check the plan constraint: this must not shell out to `serve` / ray.serve.
    service = VllmServiceConfig(type="vllm", container="vllm:latest", model="org/model")
    cmd = _command(service, nodes=2)
    assert "ray.serve" not in cmd
    assert "serve.run" not in cmd


def test_build_vllm_ray_command_installs_ray_if_missing(vllm_service):
    # Model-serving images (e.g. vllm/vllm-openai) don't necessarily bundle the ray CLI.
    cmd = _command(vllm_service, nodes=2)
    assert 'command -v ray >/dev/null 2>&1 || pip install -q "ray[default,serve]==2.59.0"' in cmd


def test_build_vllm_ray_command_raises_symmetric_run_node_wait_timeout(vllm_service):
    # Default 30s node-join wait is too short for slow image pulls; must be exported before use.
    cmd = _command(vllm_service, nodes=2)
    assert "export RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT=" in cmd
    assert cmd.index("export RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT=") < cmd.index("ray symmetric-run")


def test_build_vllm_ray_command_worker_waits_for_head_port(vllm_service):
    # Worker nodes poll RAY_HEAD_NODE_IP before calling ray symmetric-run or ray start.
    cmd = _command(vllm_service, nodes=2)
    assert "/dev/tcp/${RAY_HEAD_NODE_IP%:*}/${RAY_HEAD_NODE_IP##*:}" in cmd
    assert "${SLURM_NODEID:-0}" in cmd
    # Wait must precede the symmetric-run --help probe, covering both Ray branches.
    assert cmd.index("/dev/tcp/${RAY_HEAD_NODE_IP%:*}/${RAY_HEAD_NODE_IP##*:}") < cmd.index(
        "if ray symmetric-run --help"
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ray_bootstrap(cmd: str, tmp_path: Path, *, node_id: int, port: int, wait_s: int, help_rc: int = 0):
    """Rendered bootstrap with a short head wait and a fake `ray` that records its calls."""
    default = f"RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT={RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT_S}\n"
    assert cmd.count(default) == 1
    script = (
        'ray() { echo "$*" >> "$RAY_CALLS"; [ "$2" != --help ] || return "$RAY_HELP_RC"; }\nexport -f ray\n'
        + cmd.replace(default, f"RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT={wait_s}\n")
    )
    env = {
        **os.environ,
        "SLURM_NODEID": str(node_id),
        "RAY_HEAD_NODE_IP": f"127.0.0.1:{port}",
        "RAY_CALLS": str(tmp_path / "ray_calls"),
        "RAY_HELP_RC": str(help_rc),
    }
    return ["bash", "-c", script], env


@pytest.mark.parametrize(
    "help_rc, join_call",
    [(0, "symmetric-run --address 127.0.0.1:{port} --min-nodes 2"), (1, "start --address=127.0.0.1:{port}")],
    ids=["symmetric-run", "older-ray-fallback"],
)
def test_build_vllm_ray_command_worker_waits_for_late_head(vllm_service, tmp_path, help_rc, join_call):
    # A Ray 2.59 symmetric-run worker gives up on a head that is ~40s late; the worker
    # must not start Ray until the head's GCS port accepts connections.
    port = _free_port()
    argv, env = _ray_bootstrap(
        _command(vllm_service, nodes=2),
        tmp_path,
        node_id=1,
        port=port,
        wait_s=30,
        help_rc=help_rc,
    )
    proc = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(2)
        assert proc.poll() is None, proc.communicate()
        assert not (tmp_path / "ray_calls").exists()
        with socket.create_server(("127.0.0.1", port)):
            _, stderr = proc.communicate(timeout=10)
    finally:
        proc.kill()

    assert proc.returncode == 0, stderr
    assert (tmp_path / "ray_calls").read_text().splitlines()[-1].startswith(join_call.format(port=port))


def test_build_vllm_ray_command_worker_fails_when_head_never_comes_up(vllm_service, tmp_path):
    argv, env = _ray_bootstrap(_command(vllm_service, nodes=2), tmp_path, node_id=1, port=_free_port(), wait_s=2)
    result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=15)

    assert result.returncode == 1
    assert "Waiting up to 2s for the Ray head" in result.stdout
    assert "timed out waiting for the Ray head" in result.stderr
    assert not (tmp_path / "ray_calls").exists()


def test_build_vllm_ray_command_head_does_not_wait_for_itself(vllm_service, tmp_path):
    # Head's port is closed until Ray starts; a head that waited would time out here.
    port = _free_port()
    argv, env = _ray_bootstrap(_command(vllm_service, nodes=2), tmp_path, node_id=0, port=port, wait_s=30)
    result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=10)

    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "ray_calls").read_text().splitlines()
    assert calls[-1].startswith(f"symmetric-run --address 127.0.0.1:{port} --min-nodes 2")


# ---------------------------------------------------------------------------
# _build_vllm_ray_command - multiple instances (data parallel) span nodes
# ---------------------------------------------------------------------------


def test_build_vllm_ray_command_dp_does_not_use_ray():
    # Multi-node DP uses vLLM's own --data-parallel-address/--headless coordination, not Ray.
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        number_of_instances=4,
    )
    cmd = _command(service, nodes=2)
    assert "ray" not in cmd
    assert "symmetric-run" not in cmd


def test_build_vllm_ray_command_dp_head_and_worker_branches():
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        number_of_instances=4,
    )
    cmd = _command(service, nodes=2)
    assert 'if [ "$SLURM_NODEID" = "0" ]; then' in cmd
    assert "--headless" in cmd
    assert "--data-parallel-size 4" in cmd
    assert "--data-parallel-size-local 2" in cmd
    assert '--data-parallel-address "$HEAD_NODE_IP"' in cmd
    assert "--data-parallel-rpc-port 13345" in cmd
    assert "--data-parallel-start-rank $(( SLURM_NODEID * 2 ))" in cmd


# ---------------------------------------------------------------------------
# _build_vllm_ray_serve_command / Ray Serve gateway selection
# ---------------------------------------------------------------------------


def test_build_vllm_ray_serve_command_single_node_no_ray_bootstrap(vllm_service):
    cmd = _command(_with_ray_serve(vllm_service), nodes=1)
    assert "ray_serve_gateway.py" in cmd
    assert "base64 -d" in cmd
    assert "git clone" not in cmd  # no gym_install needed - the gateway's source is embedded
    assert "ray symmetric-run" not in cmd
    assert "vllm serve" not in cmd  # the gateway itself launches vllm serve, not this bash command


def test_build_vllm_ray_serve_command_embeds_actual_gateway_source(vllm_service):
    # The base64 blob must decode back to the real, current ray_serve_gateway.py source.
    cmd = _command(_with_ray_serve(vllm_service), nodes=1)
    match = re.search(r"printf '%s' '([A-Za-z0-9+/=]+)' \| base64 -d > ray_serve_gateway\.py", cmd)
    assert match, cmd
    decoded = base64.b64decode(match.group(1)).decode()
    assert decoded == _RAY_SERVE_GATEWAY_SOURCE_PATH.read_text()


def test_embedded_gateway_imports_nothing_from_nemo_gym():
    """The embedded gateway has to run where `nemo_gym` was never installed.

    Only this one file is written into the vLLM container, with aiohttp and Ray installed
    beside it and no `driver.gym_install`. A `nemo_gym` import therefore fails at import
    time, before argv is parsed, and the model service never becomes available. Parsed
    rather than grepped so an import inside a function counts too: deferring one only
    moves the failure to the first call.
    """
    tree = ast.parse(_RAY_SERVE_GATEWAY_SOURCE_PATH.read_text())

    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module)

    offenders = sorted(name for name in imported if name == "nemo_gym" or name.startswith("nemo_gym."))
    assert not offenders, f"ray_serve_gateway.py must stay self-contained, but imports {offenders}"


def test_build_vllm_ray_serve_command_single_node_ensures_ray_installed(vllm_service):
    # Regression test: the single-node path invokes python3 directly, so ray isn't guaranteed
    # importable there unlike the multi-node path (gated via `ray symmetric-run`/`ray start`).
    cmd = _command(_with_ray_serve(vllm_service), nodes=1)
    assert 'command -v ray >/dev/null 2>&1 || pip install -q \\"ray[default,serve]==2.59.0\\"' in cmd
    assert cmd.index("command -v ray") < cmd.index("python3 ray_serve_gateway.py")


def test_build_vllm_ray_serve_command_single_node_ray_guard_does_not_bypass_earlier_failure(vllm_service, tmp_path):
    # Regression test: without parens around the ray guard, && and || precedence would let an
    # earlier step's failure be masked by the ray-install fallback, launching the gateway anyway.
    cmd = _command(_with_ray_serve(vllm_service), nodes=1)

    inner = cmd.replace("pip install --quiet aiohttp", "false").replace(
        "python3 ray_serve_gateway.py", "echo GATEWAY_LAUNCHED"
    )
    script = 'command() { [ "$2" = ray ] && return 1 || builtin command "$@"; }\nexport -f command\n' + inner + "\n"
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10, cwd=tmp_path)

    assert result.returncode != 0
    assert "GATEWAY_LAUNCHED" not in result.stdout


def test_build_vllm_ray_serve_command_single_node_model_with_space_survives_quoting(tmp_path):
    # Regression test: shlex.quote() wraps a model name with a space in literal single quotes,
    # which would terminate the outer bash -lc '...' wrapper early if not double-quote-escaped.
    service = VllmServiceConfig(type="vllm", container="vllm:latest", model="org/my model")
    cmd = _command(_with_ray_serve(service), nodes=1)

    # Stub pip so the aiohttp install and the ray fallback (taken when ray isn't on PATH) never install for real.
    inner = cmd.replace("python3 ray_serve_gateway.py", "fake_gateway")
    script = (
        'pip() { :; }\nfake_gateway() { for a in "$@"; do echo "ARG:$a"; done; }\nexport -f pip fake_gateway\n'
        + inner
        + "\n"
    )
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    args = [line.removeprefix("ARG:") for line in result.stdout.splitlines()]
    assert "--model" in args, f"corrupted command, got args: {args}"
    assert args[args.index("--model") + 1] == "org/my model"


def test_build_vllm_ray_serve_command_multi_node_wraps_in_symmetric_run(vllm_service):
    cmd = _command(_with_ray_serve(vllm_service), nodes=2, gpus_per_node=8)
    assert "ray symmetric-run" in cmd
    assert "--min-nodes 2" in cmd
    assert "ray_serve_gateway.py" in cmd
    assert "base64 -d" in cmd


def test_build_vllm_ray_serve_command_multi_node_raises_queue_length_response_deadline(vllm_service):
    # Default replica queue-length RPC deadline (0.1s) is too tight for cross-node hops; must be
    # exported before `ray start`/`ray symmetric-run` runs so every node's raylet has it from birth.
    cmd = _command(_with_ray_serve(vllm_service), nodes=2, gpus_per_node=8)
    assert "export RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S=" in cmd
    assert cmd.index("export RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S=") < cmd.index("ray symmetric-run")


def test_build_vllm_ray_serve_command_multi_node_spreads_requests_over_all_replicas(vllm_service):
    # The head node's proxy would otherwise keep every request on its local replica, which never
    # fills, so it must be switched off before `ray start`/`ray symmetric-run` starts the proxy.
    cmd = _command(_with_ray_serve(vllm_service), nodes=2, gpus_per_node=8)
    assert "export RAY_SERVE_PROXY_PREFER_LOCAL_NODE_ROUTING=0" in cmd
    assert cmd.index("export RAY_SERVE_PROXY_PREFER_LOCAL_NODE_ROUTING=0") < cmd.index("ray symmetric-run")


def test_build_vllm_ray_serve_command_multi_node_chain_survives_symmetric_run_entrypoint(vllm_service):
    # Regression test: the whole write-then-install-then-launch chain must reach `ray symmetric-run`
    # as one opaque token, not get split by the outer bash -lc live-parsing its own && operators.
    cmd = _command(_with_ray_serve(vllm_service), nodes=2, gpus_per_node=8)

    script = cmd.replace(
        "ray symmetric-run",
        'fake_symmetric_run() { for a in "$@"; do echo "ARG:$a"; done; }; fake_symmetric_run',
    ).replace("if ray symmetric-run --help", "if true")
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10)

    assert result.returncode == 0, result.stderr
    args = [line.removeprefix("ARG:") for line in result.stdout.splitlines()]
    assert args[-3:-1] == ["bash", "-c"]
    chain = args[-1]
    assert "base64 -d" in chain
    assert "&&" in chain
    assert "python3 ray_serve_gateway.py" in chain


def test_build_vllm_ray_serve_command_passes_gpus_per_node():
    service = VllmServiceConfig(type="vllm", container="vllm:latest", model="org/model", use_ray_serve=True)
    assert "--gpus-per-node 8" in _command(service, nodes=2, gpus_per_node=8)


def test_build_vllm_ray_serve_command_omits_gpus_per_node_when_unknown(vllm_service):
    cmd = _command(_with_ray_serve(vllm_service), nodes=1)
    assert "--gpus-per-node" not in cmd


def test_build_vllm_ray_serve_command_passes_flags():
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        port=9000,
        tensor_parallel_size=8,
        pipeline_parallel_size=2,
        number_of_instances=2,
        trust_remote_code=True,
    )
    cmd = _command(_with_ray_serve(service), nodes=4, gpus_per_node=8)
    assert "--model org/model" in cmd
    assert "--port 9000" in cmd
    assert "--tensor-parallel-size 8" in cmd
    assert "--pipeline-parallel-size 2" in cmd
    assert "--number-of-instances 2" in cmd
    assert "--trust-remote-code" in cmd


def test_build_vllm_ray_serve_command_passes_served_model_name_and_extra_args():
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        served_model_name="my-model",
        extra_args="--max-model-len 8192",
    )
    cmd = _command(_with_ray_serve(service), nodes=1)
    assert "--served-model-name my-model" in cmd
    assert "--extra-args '--max-model-len 8192'" in cmd


def test_build_service_command_uses_ray_serve_when_opted_in(vllm_service):
    vllm_service.use_ray_serve = True
    cmd = _command(vllm_service, nodes=1, gpus_per_node=8)
    assert "ray_serve_gateway.py" in cmd


def test_build_service_command_default_ignores_ray_serve_single_node(vllm_service):
    cmd = _command(vllm_service, nodes=1, gpus_per_node=8)
    assert "ray_serve_gateway" not in cmd
    assert "vllm serve" in cmd


def test_build_service_command_mandatory_ray_serve_when_instance_spans_nodes():
    # TP*PP=16 > 8 GPUs/node forces Ray Serve on automatically, with no use_ray_serve set.
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        tensor_parallel_size=8,
        pipeline_parallel_size=2,
        number_of_instances=2,
    )
    cmd = _command(service, nodes=4, gpus_per_node=8)
    assert "ray_serve_gateway.py" in cmd


def test_build_service_command_default_multi_instance_multi_node_unchanged():
    # tp_pp=8 fits within 8 gpus/node - stays on the existing (non-Ray) multi-node DP path.
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="org/model",
        tensor_parallel_size=8,
        number_of_instances=4,
    )
    cmd = _command(service, nodes=2, gpus_per_node=8)
    assert "ray_serve_gateway" not in cmd
    assert "--headless" in cmd


# ---------------------------------------------------------------------------
# render_gym_cmd
# ---------------------------------------------------------------------------


def test_render_gym_cmd_subcommand():
    out = render_gym_cmd("eval run", "GYM_CMD", ["+foo=bar"])
    assert out.startswith("GYM_CMD=(")
    assert "gym eval run" in out
    assert "+foo=bar" in out


def test_render_gym_cmd_prepare():
    out = render_gym_cmd("eval prepare", "GYM_PREPARE_CMD", [])
    assert "gym eval prepare" in out
    assert "GYM_PREPARE_CMD=(" in out


# ---------------------------------------------------------------------------
# render_driver_entrypoint
# ---------------------------------------------------------------------------


def _script_with_run(run):
    config = SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {"run": run}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )
    compute = next(iter(config.compute.values()))
    return build_sbatch_script(config, "gsm8k", config.driver.benchmarks["gsm8k"], compute, Path("/remote/jobs/gsm8k"))


def test_implicit_policy_model_type_is_openai_model():
    script = _script_with_run({})
    assert "--model-type openai_model" in script
    assert "+policy_model.responses_api_models.openai_model.openai_base_url=http://localhost:8000/v1" in script


def test_explicit_policy_reference_sets_the_model_type_to_the_key_written():
    # lmarena_v3 ships its own vllm_model policy that a second composed server would collide with.
    script = _script_with_run({"policy_model": {"responses_api_models": {"vllm_model": "service:vllm_model"}}})
    assert "--model-type vllm_model" in script
    assert "--model-type openai_model" not in script
    assert "+policy_model.responses_api_models.vllm_model.base_url=http://localhost:8000/v1" in script


def test_empty_policy_model_composes_nothing():
    script = _script_with_run({"policy_model": {}})
    assert "--model-type" not in script
    assert "policy_model" not in script
    assert "policy_base_url" not in script


def test_render_driver_entrypoint_no_install_no_prepare():
    out = render_driver_entrypoint(None, None, None)
    assert out == '"${GYM_CMD[@]}"'


def test_render_driver_entrypoint_with_gym_install():
    out = render_driver_entrypoint("https://github.com/NVIDIA-NeMo/gym", "main", None)
    assert "git clone" in out
    # `git -C "$GYM_SRC/gym" checkout`, not `git checkout`: the clone is
    # out-of-tree. See test_gym_install_does_not_clone_into_the_job_directory.
    assert "checkout main" in out
    assert "uv venv --seed .venv" in out
    assert "source .venv/bin/activate" in out
    assert "uv sync --locked" in out
    assert "--system" not in out
    assert "--break-system-packages" not in out
    assert 'exec "$@"' in out
    assert '"${GYM_CMD[@]}"' in out


@pytest.mark.parametrize("failed_command", ["clone", "checkout"])
def test_driver_checkout_failure_stops_before_environment_setup(tmp_path: Path, failed_command: str) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    marker = tmp_path / "uv-was-run"
    scripts = {
        "curl": "#!/bin/bash\nexit 0\n",
        "git": (
            "#!/bin/bash\n"
            f"if [[ $1 == {shlex.quote(failed_command)} ]]; then exit 73; fi\n"
            'if [[ $1 == clone ]]; then mkdir -p "${@: -1}"; fi\n'
            "exit 0\n"
        ),
        "uv": f"#!/bin/bash\ntouch {shlex.quote(str(marker))}\nexit 0\n",
    }
    for name, content in scripts.items():
        path = tools / name
        path.write_text(content)
        path.chmod(0o755)
    entrypoint = render_driver_entrypoint("https://example.invalid/gym", "pinned-ref", None, cleanup=True)
    result = subprocess.run(
        ["bash", "-c", "GYM_CMD=(true); " + entrypoint],
        cwd=tmp_path,
        env={"HOME": str(tmp_path), "PATH": f"{tools}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 73, result.stderr
    assert not marker.exists()


def test_render_driver_entrypoint_puts_uv_on_path_without_env_file():
    # The uv installer does not write $HOME/.local/bin/env when that directory is
    # already on PATH, so sourcing it would abort the `set -e` preamble.
    out = render_driver_entrypoint("https://github.com/NVIDIA-NeMo/gym", "main", None)
    assert ".local/bin/env" not in out
    assert 'export PATH="$HOME/.local/bin:$PATH"' in out
    assert out.index("astral.sh/uv/install.sh") < out.index('export PATH="$HOME/.local/bin:$PATH"')
    assert out.index('export PATH="$HOME/.local/bin:$PATH"') < out.index("uv venv --seed .venv")


def _run_private_uv_entrypoint(
    tmp_path: Path,
    *,
    shared_uv: str,
    tmpdir: Path | None = None,
    uv_version: str = "0.0.0",
    required_version: str | None = None,
    fresh_uv_version: str | None = None,
    check: bool = True,
) -> tuple[str, Path, Path]:
    """Run a private-uv reader entrypoint with stub git, uv and curl; return its report, the shared uv and curl log."""
    home, tools = tmp_path / "home", tmp_path / "tools"
    (home / ".local/bin").mkdir(parents=True)
    tools.mkdir()
    # `uv venv` records the interpreter preference it ran with, which decides whether a Python on PATH may be used.
    fake_uv = (
        '#!/bin/bash\ncase "$1" in --version) echo "uv ' + uv_version + '";; venv) mkdir -p .venv/bin; '
        "printf 'export VIRTUAL_ENV=%q\\n' \"$PWD/.venv\" > .venv/bin/activate; "
        'printf %s "${UV_PYTHON_PREFERENCE:-unset}" > .venv/python-preference;; esac\n'
    )
    shared = home / ".local/bin/uv"
    if shared_uv != "missing":
        shared.write_text(fake_uv if shared_uv == "working" else "#!/bin/bash\nexit 1\n")
        shared.chmod(0o755)
    # The clone declares the extras the entrypoint asks for, and `python` is the one that reads them.
    (tools / "git").write_text(
        '#!/bin/bash\nif [[ $1 == clone ]]; then mkdir -p "${@: -1}"; '
        'printf "[tool.uv]\\n%b[project.optional-dependencies]\\nray = []\\n" '
        + shlex.quote(f'required-version = "{required_version}"\\n' if required_version else "")
        + ' > "${@: -1}/pyproject.toml"; fi\nexit 0\n'
    )
    (tools / "python").symlink_to(sys.executable)
    curl_log = tmp_path / "curl.log"
    # Like uv's installer: the target is UV_UNMANAGED_INSTALL, else UV_INSTALL_DIR, and only an install that is not
    # unmanaged writes the user-level receipt.
    installer = (
        'dir="${UV_UNMANAGED_INSTALL:-${UV_INSTALL_DIR:-$HOME/.local/bin}}"; mkdir -p "$dir"; printf %s '
        + shlex.quote(fake_uv.replace(uv_version, fresh_uv_version or uv_version, 1))
        + ' > "$dir/uv"; chmod +x "$dir/uv"; if [ -z "${UV_UNMANAGED_INSTALL:-}" ]; then '
        'mkdir -p "$HOME/.config/uv"; echo "{\\"install_prefix\\":\\"$dir\\"}" > "$HOME/.config/uv/uv-receipt.json"; fi'
    )
    (tools / "curl").write_text(
        f"#!/bin/bash\necho called >> {shlex.quote(str(curl_log))}\necho {shlex.quote(installer)}\n"
    )
    for tool in ("git", "curl"):
        (tools / tool).chmod(0o755)
    report = (
        'echo "UV=$(command -v uv) CACHE=$UV_CACHE_DIR PYTHONS=$UV_PYTHON_INSTALL_DIR SRC=$GYM_SRC '
        'VENV_PREFERENCE=$(cat .venv/python-preference)"'
    )
    out = render_driver_entrypoint(
        "https://github.com/NVIDIA-NeMo/gym", "main", None, command=report, cleanup=True, private_uv=True
    )
    env = {"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin"} | ({"TMPDIR": str(tmpdir)} if tmpdir else {})
    result = subprocess.run(["bash", "-c", out], env=env, capture_output=True, text=True, check=check)
    if not check:
        assert result.returncode != 0, result.stdout + result.stderr
        return result.stdout + result.stderr, shared, curl_log
    return result.stdout, shared, curl_log


def test_a_private_uv_older_than_the_checkout_requires_is_replaced_by_a_fresh_install(tmp_path: Path) -> None:
    out, shared, curl_log = _run_private_uv_entrypoint(
        tmp_path,
        shared_uv="working",
        uv_version="0.11.32",
        fresh_uv_version="0.13.8",
        required_version=">=0.13.4",
    )
    fields = dict(part.split("=", 1) for part in out.split())
    assert curl_log.exists()  # the fresh install ran
    assert fields["UV"] == f"{fields['SRC']}/uv-bin/uv"
    assert "VENV_PREFERENCE=only-managed" in out  # and the read went on
    assert "0.11.32" in shared.read_text()  # the user's own uv is left as it was


def test_a_private_uv_that_stays_too_old_after_the_fresh_install_fails_naming_both_versions(tmp_path: Path) -> None:
    out, _, _ = _run_private_uv_entrypoint(
        tmp_path, shared_uv="working", uv_version="0.11.32", required_version=">=0.13.4", check=False
    )
    assert "uv 0.11.32" in out and "0.13.4" in out and "older" in out
    assert "VENV_PREFERENCE" not in out  # stopped before `uv venv` and the command


@pytest.mark.parametrize("uv_version", ["0.13.4", "0.13.10", "1.0.0"])
def test_a_private_uv_that_meets_the_requirement_runs_on(tmp_path: Path, uv_version: str) -> None:
    out, _, curl_log = _run_private_uv_entrypoint(
        tmp_path, shared_uv="working", uv_version=uv_version, required_version=">=0.13.4"
    )
    assert "VENV_PREFERENCE=only-managed" in out
    assert not curl_log.exists()  # no reinstall when the copy already meets the requirement


@pytest.mark.parametrize("shared_uv", ["working", "broken", "missing"])
def test_a_private_uv_entrypoint_runs_its_own_uv_and_cache(tmp_path: Path, shared_uv: str) -> None:
    # Concurrent readers on other hosts replace the shared uv binary and cache on a network home; a uv
    # running from those files dies with SIGBUS, so each reader runs a private copy with a host-local cache.
    stdout, shared, curl_log = _run_private_uv_entrypoint(tmp_path, shared_uv=shared_uv)

    fields = dict(part.split("=", 1) for part in stdout.split())
    assert fields["UV"] == f"{fields['SRC']}/uv-bin/uv"
    assert fields["CACHE"] == f"/tmp/gym-uv-cache-{os.getuid()}"
    # Managed Pythons are never shared: each read installs its own under its temporary directory.
    assert fields["PYTHONS"] == f"{fields['SRC']}/uv-python"
    # ... and its venv is built on one of them only: a compatible Python on PATH (`~/.local/bin` stays on it) is
    # never selected in its place.
    assert fields["VENV_PREFERENCE"] == "only-managed"
    assert fields["SRC"].startswith("/tmp/gym-install-")
    # A working uv is copied, not reinstalled over the shared one; a broken or missing one is replaced by an
    # install into the private dir, and the shared file is left as it was.
    assert curl_log.exists() is (shared_uv != "working")
    assert shared.exists() is (shared_uv != "missing")
    if shared_uv == "broken":
        assert shared.read_text() == "#!/bin/bash\nexit 1\n"
    # The disposable install is unmanaged: no user-level receipt points at a directory deleted after the read.
    assert not (shared.parents[2] / ".config/uv/uv-receipt.json").exists()


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs a real uv to select the interpreter")
def test_a_private_uv_reader_never_bases_its_venv_on_a_shared_python_on_path(tmp_path: Path) -> None:
    # A compatible interpreter linked in the shared `~/.local/bin` is what a real uv selects first unless only
    # managed Pythons are allowed. Downloads are disabled here, so the read must fail rather than build its venv
    # on that shared interpreter.
    home, tools = tmp_path / "home", tmp_path / "tools"
    (home / ".local/bin").mkdir(parents=True)
    tools.mkdir()
    shutil.copy(shutil.which("uv"), home / ".local/bin/uv")
    shared_python = home / ".local/bin" / f"python{sys.version_info[0]}.{sys.version_info[1]}"
    shared_python.symlink_to(Path(sys.executable).resolve())
    (tools / "git").write_text('#!/bin/bash\n[[ $1 == clone ]] && mkdir -p "${@: -1}"\nexit 0\n')
    (tools / "git").chmod(0o755)
    report = "python -c 'import sys; print(\"BASE=\" + sys.base_prefix)'"
    out = render_driver_entrypoint(
        "https://github.com/NVIDIA-NeMo/gym", "main", None, command=report, cleanup=True, private_uv=True
    )
    env = {
        "HOME": str(home),
        "PATH": f"{tools}:/usr/bin:/bin",
        "TMPDIR": str(tmp_path),
        "UV_PYTHON_DOWNLOADS": "never",
    }
    result = subprocess.run(["bash", "-c", out], env=env, capture_output=True, text=True, timeout=120)

    assert "BASE=" not in result.stdout, result.stdout
    assert f"interpreter at: {home}" not in result.stderr, result.stderr
    assert result.returncode != 0
    assert "managed installations" in result.stderr, result.stderr


def test_the_driver_entrypoint_keeps_the_shared_uv_install() -> None:
    out = render_driver_entrypoint("https://github.com/NVIDIA-NeMo/gym", "main", None)
    assert "UV_CACHE_DIR" not in out and "uv-bin" not in out


def test_render_driver_entrypoint_installs_git_if_missing():
    # The driver container (e.g. a minimal python image) may not bundle git.
    out = render_driver_entrypoint("https://github.com/NVIDIA-NeMo/gym", "main", None)
    assert "command -v git >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git)" in out
    assert out.index("command -v git") < out.index("git clone")


def test_render_driver_entrypoint_with_prepare():
    out = render_driver_entrypoint(None, None, "gym eval prepare +foo=bar")
    assert "gym eval prepare +foo=bar" in out
    assert 'exec "$@"' in out


def test_render_driver_entrypoint_install_and_prepare():
    out = render_driver_entrypoint("https://github.com/NVIDIA-NeMo/gym", "v1.0", "gym eval prepare")
    assert "git clone" in out
    assert "checkout v1.0" in out
    assert "gym eval prepare" in out
    assert 'exec "$@"' in out


def test_worker_command_drops_api_server_count():
    """vLLM exits on `--api-server-count` in headless mode before loading anything:
    "no API servers are started in headless mode". The flag is valid on the head
    node and arrives via the service's own extra_args, so only the worker branch
    is stripped. A real mmlu-prox run lost all five workers to this.
    """
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="/checkpoint",
        tensor_parallel_size=4,
        number_of_instances=2,
        extra_args="--api-server-count 1 --enable-prefix-caching",
    )
    block = _command(service, nodes=2)
    head, worker = block.split("else")

    assert "--api-server-count 1" in head
    assert "--headless" in worker
    assert "--api-server-count" not in worker
    # Stripping must not take the neighbouring flag with it.
    assert "--enable-prefix-caching" in worker


def test_multi_instance_multi_node_command_survives_the_shell():
    """vLLM's JSON flags are single-quoted, and the DP branches are embedded in a
    single-quoted `bash -lc '...'`. Unescaped they end the block early and the
    whole invocation word-splits -- a real mmlu-prox submission died of this with
    "/usr/bin/env: Argument list too long". Run the rendered block through bash
    and check the JSON arrives as one argument.
    """
    service = VllmServiceConfig(
        type="vllm",
        container="vllm:latest",
        model="/checkpoint",
        tensor_parallel_size=4,
        number_of_instances=2,
        extra_args='--hf-overrides \'{"architectures":["Custom"],"norm_mean":[0.5,0.5]}\'',
    )
    block = _command(service, nodes=2)

    # Replace `vllm serve` with a printf that dumps one argument per line, so the
    # test observes what the shell actually passed rather than the rendered text.
    # Double quotes, because this substitution happens AFTER rendering and so is
    # not itself escaped -- single quotes here would break the block the test is
    # checking.
    script = "SLURM_NODEID=0 HEAD_NODE_IP=1.2.3.4 " + block.replace("vllm serve", 'printf "%s\\n"', 2)
    argv = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.splitlines()

    assert '{"architectures":["Custom"],"norm_mean":[0.5,0.5]}' in argv


def test_render_driver_entrypoint_prepare_arg_with_spaces_survives_the_shell():
    """A prepare argument containing spaces must reach Hydra as ONE word.

    The entrypoint body is embedded in a single-quoted `bash -c '...'`, so an
    inner single quote ends the outer string instead of nesting. Without
    escaping, gdpval's real prepare argument word-split and Hydra failed with
    "no viable alternative at input '[{num_tasks:'". Asserting on the rendered
    string would not catch that -- only running it through a shell does.
    """
    arg = "+multistage.stages=[{num_tasks: 45, waivable: [timeout, transient]}]"
    out = render_driver_entrypoint(None, None, f"printf '%s\\n' {shlex.quote(arg)}")

    script = out.replace('exec "$@"', ":").replace('"${GYM_CMD[@]}"', "''")
    printed = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.splitlines()

    assert printed == [arg]


def test_render_driver_entrypoint_no_install_no_prepare_has_no_set_e():
    # The trivial path isn't wrapped in bash -c at all, so there's no
    # preamble for a failure to silently fall through in the first place.
    out = render_driver_entrypoint(None, None, None)
    assert "set -euo pipefail" not in out


def test_render_driver_entrypoint_with_gym_install_sets_e():
    out = render_driver_entrypoint("https://github.com/NVIDIA-NeMo/gym", "main", None)
    assert "set -euo pipefail" in out
    # Must be the first statement, ahead of the clone/checkout/install, so a
    # failure anywhere in the preamble aborts instead of falling through to
    # exec "$@" against whatever was already on disk/PATH.
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    assert lines[0] == "bash -c '"
    assert lines[1] == "set -euo pipefail"


def test_render_driver_entrypoint_with_prepare_sets_e():
    out = render_driver_entrypoint(None, None, "gym eval prepare +foo=bar")
    assert "set -euo pipefail" in out


# ---------------------------------------------------------------------------
# _with_default_capture_dir
# ---------------------------------------------------------------------------


def test_with_default_capture_dir_injects_when_observability_on():
    run = {"observability_enabled": True}
    out = _with_default_capture_dir(run, Path("/remote/jobs/gym-job-20260729/gsm8k"))
    assert out["model_call_capture_dir"] == "/remote/jobs/gym-job-20260729/gsm8k/model-calls"


@pytest.mark.parametrize("enabled", [True, False])
def test_with_default_capture_dir_explicit_value_wins(enabled):
    run = {"observability_enabled": enabled, "model_call_capture_dir": "/custom/path"}
    out = _with_default_capture_dir(run, Path("/remote/jobs/gym-job-20260729/gsm8k"))
    assert out["observability_enabled"] is enabled
    assert out["model_call_capture_dir"] == "/custom/path"


def test_with_default_capture_dir_no_injection_when_observability_off():
    run = {"split": "benchmark", "observability_enabled": False}
    out = _with_default_capture_dir(run, Path("/remote/jobs/gym-job-20260729/gsm8k"))
    assert "model_call_capture_dir" not in out


def test_with_default_capture_dir_does_not_mutate_input():
    run = {}
    _with_default_capture_dir(run, Path("/remote/jobs/gym-job-20260729/gsm8k"))
    assert run == {}


# ---------------------------------------------------------------------------
# _with_resume_flag
# ---------------------------------------------------------------------------


def test_with_resume_flag_injects_when_resumable():
    assert _with_resume_flag({"split": "benchmark"}, True) == {"split": "benchmark", "resume_from_cache": True}


def test_with_resume_flag_no_injection_when_not_resumable():
    run = {"split": "benchmark"}
    assert _with_resume_flag(run, False) == run


def test_with_resume_flag_explicit_value_wins():
    run = {"resume_from_cache": False}
    assert _with_resume_flag(run, True) == {"resume_from_cache": False}


def test_with_resume_flag_does_not_mutate_input():
    run = {"split": "benchmark"}
    _with_resume_flag(run, True)
    assert "resume_from_cache" not in run


# ---------------------------------------------------------------------------
# build_sbatch_script (integration)
# ---------------------------------------------------------------------------


def test_build_sbatch_script_resumable_adds_prologue_and_resume_flag(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {
                "container": "python:3.12",
                "benchmarks": {"gsm8k": {"resumable": {"max_retries": 5, "max_walltime": "10:00:00"}}},
            },
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "# --- Auto-resume chain ---" in script
    assert '_this_script="$OUTPUT_DIR/job.sh"' in script
    assert "_gym_accumulated >= 36000" in script
    assert "_gym_max_retries=5" in script
    assert "+resume_from_cache=True" in script
    # Right after the driver step, which it reads the status of, the job ends its own chain when the run is complete.
    assert "\n_gym_run_driver\n" + render_resume_epilogue() + "\n" in script


def test_build_sbatch_script_not_resumable_omits_prologue(submit_config, bench_dir):
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    compute = next(iter(submit_config.compute.values()))
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)
    assert "Auto-resume chain" not in script
    assert render_resume_epilogue() not in script
    # Only a resubmit (see test_eval_resubmit.py) turns resume on for a run that is not resumable.
    assert "\n    +resume_from_cache=True" not in script


def test_build_sbatch_script_nested_list_of_mappings_reaches_hydra_intact(bench_dir):
    stages = [{"num_tasks": 4}, {"num_tasks": 24}]
    config = SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {"container": "python:3.12", "benchmarks": {"gdpval": {"run": {"stages": stages}}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gdpval"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gdpval", benchmark, compute, bench_dir)
    # Let bash split the rendered GYM_CMD array, so what is parsed is what the driver receives.
    array = script[script.index("GYM_CMD=(") :].split("\n)\n", 1)[0] + "\n)"
    words = subprocess.run(
        ["bash", "-c", array + '\nprintf "%s\\n" "${GYM_CMD[@]}"'], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    (override,) = [w for w in words if w.startswith("+stages=")]
    assert OverridesParser.create().parse_overrides([override])[0].value() == stages


def test_build_sbatch_script_auto_default_capture_dir(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {
                "container": "python:3.12",
                "benchmarks": {"gsm8k": {"run": {}}},
            },
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "+observability_enabled=True" in script
    assert f"+model_call_capture_dir={bench_dir / 'model-calls'}" in script


def test_build_sbatch_script_explicit_capture_dir_wins(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {
                "container": "python:3.12",
                "benchmarks": {
                    "gsm8k": {"run": {"observability_enabled": True, "model_call_capture_dir": "/custom/path"}}
                },
            },
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "+model_call_capture_dir=/custom/path" in script
    assert "model-calls" not in script


def test_build_sbatch_script_no_capture_dir_when_observability_off(submit_config, bench_dir):
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    benchmark.run["observability_enabled"] = False
    compute = next(iter(submit_config.compute.values()))
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)
    assert "+observability_enabled=False" in script
    assert "model_call_capture_dir" not in script


@pytest.mark.parametrize("resumable", [False, True])
def test_every_step_uses_the_selected_slurm_account(submit_config, bench_dir, resumable):
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    benchmark.resumable = resumable
    compute = next(iter(submit_config.compute.values()))
    compute.account = "operator_account_override"
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)
    steps = [line for line in script.splitlines() if "srun --overlap" in line]
    assert len(steps) >= 2
    assert all("--account=operator_account_override" in line for line in steps)


def test_ray_head_and_worker_steps_use_the_selected_slurm_account(tmp_path):
    script = _render(tmp_path, {"ray": {"type": "ray", "container": "img", "node_pools": ["gpu", "aux"]}})
    steps = [line for line in script.splitlines() if "srun --overlap" in line]
    assert any("ray start --block --head" in line for line in steps)
    assert any("--output=logs/ray_aux_workers-" in line for line in steps)
    assert all("--account=acct" in line for line in steps)


def test_build_sbatch_script_contains_shebang(submit_config, bench_dir):
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    compute = next(iter(submit_config.compute.values()))
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)
    assert script.startswith("#!/bin/bash")


def test_build_sbatch_script_contains_vllm_srun(submit_config, bench_dir):
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    compute = next(iter(submit_config.compute.values()))
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)
    assert "vllm serve" in script
    assert "srun --overlap" in script


@pytest.mark.parametrize(
    ("run_args", "expected"),
    [({}, True), ({"require_complete": True}, True), ({"require_complete": False}, False)],
)
def test_build_sbatch_script_driver_output_flag(submit_config, bench_dir, run_args, expected):
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    benchmark.run.update(run_args)
    compute = next(iter(submit_config.compute.values()))
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)
    assert "--output=logs/driver-$SLURM_JOB_ID.log" in script
    assert f"+require_complete={expected}" in script
    assert f"+require_complete={not expected}" not in script


def test_build_sbatch_script_output_jsonl_fpath(submit_config, bench_dir):
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    compute = next(iter(submit_config.compute.values()))
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)
    # Absolute: a relative output path lands wherever the container's cwd
    # happens to be, and cwd cannot be moved without breaking a benchmark's
    # cwd-relative prepare_script.
    assert f"+output_jsonl_fpath={bench_dir}/artifacts/rollouts.jsonl" in script


def test_build_sbatch_script_policy_model_flags(submit_config_with_policy, bench_dir):
    config = submit_config_with_policy
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "--model-type openai_model" in script
    assert "+policy_base_url=" in script
    assert "+policy_model_name=" in script


# ---------------------------------------------------------------------------
# _resolve_env
# ---------------------------------------------------------------------------


def test_resolve_env_literal():
    out = _resolve_env({"FOO": "bar", "BAZ": "qux"})
    assert "FOO=bar" in out
    assert "BAZ=qux" in out
    assert out.startswith("env ")


def test_resolve_env_value_with_spaces():
    out = _resolve_env({"MSG": "hello world"})
    assert "MSG='hello world'" in out


def test_resolve_env_empty():
    assert _resolve_env({}) == ""


def test_resolve_env_invalid_key_raises():
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        _resolve_env({"X; rm -rf /": "v"})


def test_resolve_env_valid_keys():
    out = _resolve_env({"_VALID_KEY": "a", "key1": "b", "KEY_123": "c"})
    assert "_VALID_KEY=a" in out
    assert "key1=b" in out
    assert "KEY_123=c" in out


def test_resolve_env_invalid_key_with_spaces():
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        _resolve_env({"KEY WITH SPACE": "v"})


def test_resolve_env_invalid_key_with_hyphen():
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        _resolve_env({"KEY-NAME": "v"})


def test_resolve_env_invalid_key_starts_with_digit():
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        _resolve_env({"1KEY": "v"})


def test_resolve_env_invalid_key_with_equals():
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        _resolve_env({"KEY=BAD": "v"})


def test_resolve_env_invalid_key_with_dollar():
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        _resolve_env({"$KEY": "v"})


def test_resolve_env_value_with_semicolons_is_quoted():
    out = _resolve_env({"KEY": "val;rm -rf /"})
    assert "KEY='val;rm -rf /'" in out


def test_resolve_env_value_with_newline_is_quoted():
    out = _resolve_env({"KEY": "line1\nline2"})
    assert "KEY='line1\nline2'" in out


def test_resolve_env_runtime_marker_emits_unquoted_shell_reference():
    out = _resolve_env({"FOO": "runtime:NEL_INVOCATION_ID"})
    assert "FOO=${NEL_INVOCATION_ID}" in out
    assert "'" not in out


def test_resolve_env_runtime_marker_alongside_literal():
    out = _resolve_env({"LIT": "val", "RUN": "runtime:NEL_INVOCATION_ID"})
    assert "LIT=val" in out
    assert "RUN=${NEL_INVOCATION_ID}" in out


# ---------------------------------------------------------------------------
# build_sbatch_script — env injection
# ---------------------------------------------------------------------------


def test_build_sbatch_script_resolved_tp_in_vllm_cmd(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {
                "vllm_model": {
                    "type": "vllm",
                    "container": "vllm:latest",
                    "model": "org/model",
                    "tensor_parallel_size": 8,
                }
            },
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "--tensor-parallel-size 8" in script


def test_build_sbatch_script_service_env_before_driver_env(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {
                "vllm_model": {
                    "type": "vllm",
                    "container": "vllm:latest",
                    "model": "org/model",
                    "env": {"SVC_KEY": "lit:svc_val"},
                }
            },
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}, "env": {"DRV_KEY": "lit:drv_val"}},
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    svc_env_idx = script.index("SVC_KEY=svc_val")
    drv_env_idx = script.index("DRV_KEY=drv_val")
    svc_srun_idx = script.index("--container-image=vllm:latest")
    drv_srun_idx = script.index("--container-image=python:3.12")
    # Service env prefix appears before service srun; driver env prefix appears before driver srun.
    assert svc_env_idx < svc_srun_idx
    assert drv_env_idx < drv_srun_idx
    # Service env prefix appears before driver env prefix.
    assert svc_env_idx < drv_env_idx


def test_render_service_command_with_env():
    out = _render_service_command("svc", "img:latest", "cmd", {"FOO": "bar"})
    assert "FOO=bar" in out
    # env prefix must appear before srun on the same line or earlier
    foo_idx = out.index("FOO=bar")
    srun_idx = out.index("srun")
    assert foo_idx < srun_idx


def test_render_service_command_no_env():
    out = _render_service_command("svc", "img:latest", "cmd")
    assert "export" not in out


def test_build_sbatch_script_service_env(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {
                "vllm_model": {
                    "type": "vllm",
                    "container": "vllm:latest",
                    "model": "org/model",
                    "env": {"HF_TOKEN": "lit:hf_test", "LIT": "lit:val"},
                }
            },
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "HF_TOKEN=hf_test" in script
    assert "LIT=val" in script


def test_build_sbatch_script_driver_env(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {
                "container": "python:3.12",
                "benchmarks": {"gsm8k": {}},
                "env": {"WANDB_API_KEY": "lit:wb_secret"},  # pragma: allowlist secret
            },
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "WANDB_API_KEY=wb_secret" in script


# ---------------------------------------------------------------------------
# mounts: service and driver
# ---------------------------------------------------------------------------


def test_render_service_command_with_mounts():
    out = _render_service_command("svc", "img:latest", "cmd", mounts=["/src:/dst", "/data"])
    assert "--container-mounts=/src:/dst,/data" in out


def test_render_service_command_no_mounts_by_default():
    out = _render_service_command("svc", "img:latest", "cmd")
    assert "--container-mounts" not in out


def test_render_service_command_empty_mounts_omits_flag():
    out = _render_service_command("svc", "img:latest", "cmd", mounts=[])
    assert "--container-mounts" not in out


# ---------------------------------------------------------------------------
# _render_service_command — pre_command
# ---------------------------------------------------------------------------


def test_render_service_command_no_pre_command_by_default():
    out = _render_service_command("svc", "img:latest", "vllm serve model")
    assert "bash -c" not in out
    assert (
        "srun --overlap --no-container-mount-home --container-image=img:latest --kill-on-bad-exit=1 --wait=1 "
        "--output=logs/svc-$SLURM_JOB_ID.log vllm serve model &" in out
    )


def test_render_service_command_pre_command_wraps_in_bash_c():
    out = _render_service_command("svc", "img:latest", "vllm serve model", pre_command="export FOO=bar")
    assert "bash -c 'export FOO=bar\nexec vllm serve model'" in out


def test_render_service_command_pre_command_still_backgrounded():
    out = _render_service_command("svc", "img:latest", "vllm serve model", pre_command="export FOO=bar")
    assert out.rstrip().endswith("&\nSVC_PID=$!")


def test_render_service_command_pre_command_multi_statement_round_trips():
    # Round-trip through shlex, like bash would: the bash -c argument (after
    # shell-unquoting) must be exactly pre_command + a newline + exec <command>,
    # regardless of what quote characters pre_command itself contains.
    pre_command = "export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')\nunset RAY_ADDRESS"
    out = _render_service_command("svc", "img:latest", "vllm serve model", pre_command=pre_command)
    tokens = shlex.split(out)
    assert tokens[tokens.index("bash") + 1] == "-c"
    assert tokens[tokens.index("bash") + 2] == f"{pre_command}\nexec vllm serve model"
    assert out.count("&\n") == 1  # one srun invocation, not split by the embedded newline


def test_render_service_command_pre_command_quoting_survives_single_quotes():
    # pre_command containing a single quote must not break out of the bash -c
    # quoting or split into a second shell word.
    out = _render_service_command("svc", "img:latest", "cmd", pre_command="echo 'hi'")
    assert out.count("bash -c") == 1
    tokens = shlex.split(out)
    assert tokens[tokens.index("bash") + 2] == "echo 'hi'\nexec cmd"


def test_render_service_command_pre_command_and_extra_args_coexist():
    # extra_args lands inside `command` (already appended by the caller before
    # _render_service_command is invoked); pre_command wraps the whole thing.
    out = _render_service_command(
        "svc", "img:latest", "vllm serve model --max-model-len 8192", pre_command="unset RAY_ADDRESS"
    )
    tokens = shlex.split(out)
    assert tokens[tokens.index("bash") + 2] == "unset RAY_ADDRESS\nexec vllm serve model --max-model-len 8192"


def test_build_sbatch_script_service_mounts(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {
                "vllm_model": {
                    "type": "vllm",
                    "container": "vllm:latest",
                    "model": "org/model",
                    "mounts": ["/lustre/datasets:/data", "/tmp/cache"],
                }
            },
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "--container-mounts=/lustre/datasets:/data,/tmp/cache" in script


def test_build_sbatch_script_driver_mounts(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {
                "container": "python:3.12",
                "benchmarks": {"gsm8k": {}},
                "mounts": ["/lustre/checkpoints:/ckpts"],
            },
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    # mounts flag appears on the driver srun line
    driver_srun_line = next(line for line in script.splitlines() if "python:3.12" in line)
    assert "--container-mounts=/lustre/checkpoints:/ckpts" in driver_srun_line


def test_build_sbatch_script_no_service_mounts_by_default(submit_config, bench_dir):
    """Services get no mounts unless configured. The driver and the OTel
    collector are the exceptions and always mount the job directory, because that
    is where their artifacts go -- see
    test_driver_can_write_its_artifacts_into_the_job_directory."""
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    compute = next(iter(submit_config.compute.values()))
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)

    service_lines = [
        line
        for line in script.splitlines()
        if "srun" in line
        and "--output=logs/driver-$SLURM_JOB_ID.log" not in line
        and "--output=logs/otel_collector-$SLURM_JOB_ID.log" not in line
    ]
    assert service_lines, "expected at least one service srun line"
    for line in service_lines:
        assert "--container-mounts" not in line


# ---------------------------------------------------------------------------
# _validate_mounts
# ---------------------------------------------------------------------------

from unittest.mock import MagicMock

from nemo_gym.orchestration.executors.connection import LocalConnection
from nemo_gym.orchestration.executors.slurm.executor import _validate_mounts


def _make_submit_config_with_mounts(driver_mounts=None, service_mounts=None):
    return SubmitConfig.model_validate(
        {
            "services": {
                "vllm_model": {
                    "type": "vllm",
                    "container": "vllm:latest",
                    "model": "org/model",
                    **({"mounts": service_mounts} if service_mounts is not None else {}),
                }
            },
            "compute": {"cluster": {"type": "slurm", "account": "acct", "hostname": "foo"}},
            "driver": {
                "container": "python:3.12",
                "benchmarks": {"gsm8k": {}},
                **({"mounts": driver_mounts} if driver_mounts is not None else {}),
            },
            "job": {"output_path": "/remote/jobs"},
        }
    )


def test_validate_mounts_local_passes_when_src_exists(tmp_path):
    src = str(tmp_path)
    config = _make_submit_config_with_mounts(driver_mounts=[f"{src}:/data"])
    # No exception means all srcs were found — implicitly asserted by the call completing.
    _validate_mounts(config, LocalConnection())


def test_validate_mounts_skips_a_declarative_service(tmp_path):
    config = _make_submit_config_with_mounts(driver_mounts=[f"{tmp_path}:/data"])
    config.services["hosted"] = DeclarativeServiceConfig(
        type="openai_compatible", base_url="https://grader.example.com/v1", model="g"
    )
    _validate_mounts(config, LocalConnection())


def test_validate_mounts_local_raises_for_missing_src(tmp_path):
    src = str(tmp_path / "nonexistent")
    config = _make_submit_config_with_mounts(driver_mounts=[f"{src}:/data"])
    with pytest.raises(ValueError, match="driver") as exc_info:
        _validate_mounts(config, LocalConnection())
    assert src in str(exc_info.value)


def test_validate_mounts_local_parses_flags_format(tmp_path):
    src = str(tmp_path)
    # Passes because src exists; would raise if the code checked "src:ro" as a path instead of "src".
    config = _make_submit_config_with_mounts(driver_mounts=[f"{src}:/data:ro"])
    _validate_mounts(config, LocalConnection())


def test_validate_mounts_remote_passes_when_all_exist():
    config = _make_submit_config_with_mounts(driver_mounts=["/lustre/data:/data"])
    conn = MagicMock()
    conn.run.return_value = ""  # no __GYM_MISSING lines → all exist
    _validate_mounts(config, conn)
    # Confirms conn.run was called with a check for the correct src.
    (commands,), _ = conn.run.call_args
    assert any("/lustre/data" in cmd for cmd in commands)


def test_validate_mounts_remote_raises_for_missing_src():
    config = _make_submit_config_with_mounts(service_mounts=["/lustre/missing:/data"])
    conn = MagicMock()
    conn.run.return_value = "__GYM_MISSING:/lustre/missing"
    with pytest.raises(ValueError, match="services\\.vllm_model") as exc_info:
        _validate_mounts(config, conn)
    assert "/lustre/missing" in str(exc_info.value)


def test_validate_mounts_no_mounts_passes():
    config = _make_submit_config_with_mounts()
    conn = MagicMock()
    _validate_mounts(config, conn)
    conn.run.assert_not_called()


# ---------------------------------------------------------------------------
# _render_service_command — multi-node flags
# ---------------------------------------------------------------------------


def test_render_service_command_multi_node_adds_nodes_and_ntasks():
    out = _render_service_command("vllm_model", "vllm:latest", "vllm serve model", nodes=4, ntasks=4)
    assert "--nodes=4" in out
    assert "--ntasks=4" in out


def test_render_service_command_multi_node_flags_before_container_image():
    out = _render_service_command("vllm_model", "vllm:latest", "vllm serve model", nodes=4, ntasks=4)
    assert out.index("--nodes=4") < out.index("--container-image=")


def test_render_service_command_single_node_omits_node_flags():
    out = _render_service_command("vllm_model", "vllm:latest", "vllm serve model", nodes=1, ntasks=1)
    assert "--nodes=" not in out
    assert "--ntasks=" not in out


def test_render_service_command_no_nodes_kwarg_omits_node_flags():
    out = _render_service_command("vllm_model", "vllm:latest", "vllm serve model")
    assert "--nodes=" not in out
    assert "--ntasks=" not in out


# ---------------------------------------------------------------------------
# _node_totals
# ---------------------------------------------------------------------------


def test_node_totals_empty_pools():
    compute = SlurmComputeConfig(type="slurm", account="acct")
    assert _node_totals(compute) == (0, 0)


def test_node_totals_single_pool():
    compute = SlurmComputeConfig(
        type="slurm",
        account="acct",
        node_pools={"main": NodePool(partition="gpu", nodes=4, ntasks_per_node=2)},
    )
    assert _node_totals(compute) == (4, 8)


def test_node_totals_multiple_pools():
    compute = SlurmComputeConfig(
        type="slurm",
        account="acct",
        node_pools={
            "gpu": NodePool(partition="gpu", nodes=4, ntasks_per_node=1),
            "cpu": NodePool(partition="cpu", nodes=2, ntasks_per_node=2),
        },
    )
    assert _node_totals(compute) == (6, 8)


# ---------------------------------------------------------------------------
# build_sbatch_script — multi-node srun flags
# ---------------------------------------------------------------------------


def _multi_node_config():
    return SubmitConfig.model_validate(
        {
            "services": {
                "vllm_model": {
                    "type": "vllm",
                    "container": "vllm:latest",
                    "model": "org/model",
                    "tensor_parallel_size": 8,
                }
            },
            "compute": {
                "cluster": {
                    "type": "slurm",
                    "account": "my-account",
                    "hostname": "foo",
                    "node_pools": {"main": {"partition": "gpu", "nodes": 4, "ntasks_per_node": 1}},
                }
            },
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )


def test_build_sbatch_script_multi_node_selects_ray_by_node_count(bench_dir):
    # Node count alone is enough to span the vLLM service via ray - no explicit config needed.
    config = _multi_node_config()
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    vllm_line = next(line for line in script.splitlines() if "vllm:latest" in line)
    assert "--nodes=4" in vllm_line
    assert "ray symmetric-run" in script


def test_build_sbatch_script_multi_node_vllm_srun_gets_node_flags(bench_dir):
    config = _multi_node_config()
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    vllm_line = next(line for line in script.splitlines() if "vllm:latest" in line)
    assert "--nodes=4" in vllm_line
    assert "--ntasks=4" in vllm_line


def test_build_sbatch_script_multi_node_driver_srun_gets_nodes_1(bench_dir):
    config = _multi_node_config()
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    driver_line = next(line for line in script.splitlines() if "python:3.12" in line)
    assert "--nodes=1" in driver_line
    assert "--ntasks=1" in driver_line


def test_build_sbatch_script_multi_node_node_flags_before_container_image(bench_dir):
    config = _multi_node_config()
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    vllm_line = next(line for line in script.splitlines() if "vllm:latest" in line)
    assert vllm_line.index("--nodes=4") < vllm_line.index("--container-image=")


def test_build_sbatch_script_single_node_pool_omits_node_flags_from_srun(bench_dir):
    config = SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {
                "cluster": {
                    "type": "slurm",
                    "account": "my-account",
                    "hostname": "foo",
                    "node_pools": {"main": {"partition": "gpu", "nodes": 1, "ntasks_per_node": 4}},
                }
            },
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    vllm_line = next(line for line in script.splitlines() if "vllm:latest" in line)
    driver_line = next(line for line in script.splitlines() if "python:3.12" in line)
    assert "--nodes=" not in vllm_line
    assert "--nodes=" not in driver_line


def test_build_sbatch_script_non_vllm_service_omits_node_flags_in_multi_node_job(bench_dir):
    # A plain Ray head service doesn't span nodes itself, even when the vLLM service alongside it
    # does - it must not get the whole allocation's --nodes/--ntasks (that would launch
    # `ray start --head` once per node instead of once).
    config = SubmitConfig.model_validate(
        {
            "services": {
                "vllm_model": {
                    "type": "vllm",
                    "container": "vllm:latest",
                    "model": "org/model",
                    "tensor_parallel_size": 8,
                },
                "ray_head": {"type": "ray", "container": "ray:latest"},
            },
            "compute": {
                "cluster": {
                    "type": "slurm",
                    "account": "my-account",
                    "hostname": "foo",
                    "node_pools": {"main": {"partition": "gpu", "nodes": 4, "ntasks_per_node": 1}},
                }
            },
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    vllm_line = next(line for line in script.splitlines() if "vllm:latest" in line)
    ray_line = next(line for line in script.splitlines() if "ray:latest" in line)
    assert "--nodes=4" in vllm_line
    # Once, on the driver's node -- not once per node of the allocation.
    assert '--nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1' in ray_line


# ---------------------------------------------------------------------------
# build_sbatch_script — ray prelude
# ---------------------------------------------------------------------------


def test_build_sbatch_script_ray_backend_adds_head_node_prelude(bench_dir):
    config = _multi_node_config()
    benchmark = config.driver.benchmarks["gsm8k"]
    compute = next(iter(config.compute.values()))
    script = build_sbatch_script(config, "gsm8k", benchmark, compute, bench_dir)
    assert "scontrol show hostnames" in script
    assert "ray symmetric-run" in script
    # Must be exported: it's read inside a separate `srun ... bash -lc` subprocess, which only
    # inherits *exported* environment variables, not plain shell variables from the parent script.
    assert 'export RAY_HEAD_NODE_IP="$head_node_ip:6379"' in script


def test_build_sbatch_script_vllm_service_backend_omits_ray_prelude(submit_config, bench_dir):
    benchmark = submit_config.driver.benchmarks["gsm8k"]
    compute = next(iter(submit_config.compute.values()))
    script = build_sbatch_script(submit_config, "gsm8k", benchmark, compute, bench_dir)
    assert "scontrol show hostnames" not in script
    assert "ray symmetric-run" not in script


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

from nemo_gym.orchestration.api import SlurmComputeConfig
from nemo_gym.orchestration.services import VllmServiceConfig


@pytest.fixture
def bench_dir():
    return Path("/remote/jobs/gym-job-20260729/gsm8k")


@pytest.fixture
def pool():
    return NodePool(partition="batch", nodes=1, ntasks_per_node=4)


@pytest.fixture
def compute():
    return SlurmComputeConfig(type="slurm", account="my-account", hostname="foo")


@pytest.fixture
def vllm_service():
    return VllmServiceConfig(type="vllm", container="vllm:latest", model="org/model")


@pytest.fixture
def submit_config():
    return SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )


@pytest.fixture
def submit_config_with_policy():
    return SubmitConfig.model_validate(
        {
            "services": {"vllm_model": {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}},
            "driver": {"container": "python:3.12", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": "/remote/jobs"},
        }
    )


def test_driver_can_write_its_artifacts_into_the_job_directory():
    """A run that cannot reach the job directory completes cleanly and produces
    nothing: `output_jsonl_fpath` is relative, `#SBATCH --chdir` only sets the
    host-side cwd of the batch script, and a Pyxis container starts in whatever
    directory its image declares. Both the mount and the workdir are required.
    """
    config = SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"hsg": {"type": "slurm", "account": "acct"}},
            "driver": {
                "container": "gym:latest",
                "mounts": ["/host/cache:/cache"],
                "benchmarks": {"gpqa": {}},
            },
            "job": {"output_path": "/jobs"},
        }
    )
    bench_dir = Path("/jobs/gym-job-x/gpqa")

    script = build_sbatch_script(config, "gpqa", config.driver.benchmarks["gpqa"], config.compute["hsg"], bench_dir)

    driver_line = next(line for line in script.splitlines() if "--output=logs/driver-$SLURM_JOB_ID.log" in line)
    assert f"{bench_dir}:{bench_dir}" in driver_line
    # the caller's own mounts must survive alongside the injected one
    assert "/host/cache:/cache" in driver_line
    # The output path is absolute rather than cwd-relative, and cwd is left
    # alone: a benchmark's prepare_script is resolved against cwd, so moving it
    # breaks `gym eval prepare` on a file that exists.
    assert f"+output_jsonl_fpath={bench_dir}/artifacts/rollouts.jsonl" in script
    assert "--container-workdir" not in script


def test_driver_job_dir_is_mounted_even_with_no_configured_mounts():
    config = SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"hsg": {"type": "slurm", "account": "acct"}},
            "driver": {"container": "gym:latest", "benchmarks": {"gpqa": {}}},
            "job": {"output_path": "/jobs"},
        }
    )
    bench_dir = Path("/jobs/gym-job-x/gpqa")

    script = build_sbatch_script(config, "gpqa", config.driver.benchmarks["gpqa"], config.compute["hsg"], bench_dir)

    driver_line = next(line for line in script.splitlines() if "--output=logs/driver-$SLURM_JOB_ID.log" in line)
    assert f"--container-mounts={bench_dir}:{bench_dir}" in driver_line


def test_gym_install_does_not_clone_into_the_job_directory():
    """The driver's cwd is the job directory. A clone there gives Gym a second
    copy of every built-in asset, and named lookups (`--model-type
    openai_model`) then abort as ambiguous against the installed copy."""
    entrypoint = render_driver_entrypoint(repo="https://github.com/NVIDIA-NeMo/gym", ref="abc123", prepare_cmd=None)

    assert "mktemp -d /tmp/gym-install-" in entrypoint
    assert 'git clone --filter=blob:none --no-checkout https://github.com/NVIDIA-NeMo/gym "$GYM_SRC/gym"' in entrypoint


def test_gym_install_runs_from_the_install_root():
    """A benchmark's prepare_script is relative to cwd, and a runtime image bakes no
    Gym, so the driver has to run from the clone or `gym eval prepare` cannot find
    its own script. Safe because the clone is outside the job directory and the
    driver's output path is absolute."""
    entrypoint = render_driver_entrypoint(repo="https://github.com/NVIDIA-NeMo/gym", ref="abc123", prepare_cmd=None)

    # Assert the behaviour, not the line layout: the `cd` is chained onto the
    # checkout with && rather than standing on its own line.
    assert 'cd "$GYM_SRC/gym"' in entrypoint
    assert entrypoint.index('cd "$GYM_SRC/gym"') < entrypoint.index('exec "$@"')
    # The only `cd` is into the clone -- nothing else may move cwd.
    assert entrypoint.count("cd ") == entrypoint.count('cd "$GYM_SRC/gym"')


# ---------------------------------------------------------------------------
# driver command
# ---------------------------------------------------------------------------


def _command_config(tmp_path, command, **driver):
    return SubmitConfig.model_validate(
        {
            "services": {
                "policy": {
                    "type": "vllm",
                    "container": "img",
                    "model": "/ckpt",
                    "port": 8000,
                    "served_model_name": "super",
                    "tensor_parallel_size": 4,
                }
            },
            "compute": {
                "hsg": {
                    "type": "slurm",
                    "account": "acct",
                    "node_pools": {"gpu": {"partition": "batch", "nodes": 1, "gpus_per_node": 4}},
                }
            },
            "driver": {
                "container": "efb:latest",
                "benchmarks": {"osworld": {"command": command}},
                **driver,
            },
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )


def _render_command(tmp_path, command, **driver):
    config = _command_config(tmp_path, command, **driver)
    return build_sbatch_script(
        config,
        "osworld",
        config.driver.benchmarks["osworld"],
        config.compute["hsg"],
        tmp_path / "jobs" / "x" / "osworld",
    )


def test_a_command_replaces_the_gym_run_invocation(tmp_path):
    script = _render_command(tmp_path, "run-the-harness --flag")

    assert "GYM_CMD" not in script
    assert "gym eval run" not in script
    assert "run-the-harness --flag" in script


def test_a_command_is_told_where_to_write_and_how_to_reach_the_policy(tmp_path):
    # These replace the run arguments the command no longer receives; without them
    # the script has no way to find the served model or the job directory.
    bench_dir = tmp_path / "jobs" / "x" / "osworld"
    script = _render_command(tmp_path, "harness")

    assert f"NEMO_GYM_BENCH_DIR={bench_dir}" in script
    assert "NEMO_GYM_POLICY_BASE_URL=http://localhost:8000/v1" in script
    assert "NEMO_GYM_POLICY_MODEL_NAME=super" in script
    assert "NEMO_GYM_POLICY_API_KEY=dummy" in script


def test_a_command_keeps_the_driver_env_the_config_declared(tmp_path):
    script = _render_command(tmp_path, "harness", env={"AWS_ACCESS_KEY_ID": "lit:AKIAFAKE"})

    assert "AWS_ACCESS_KEY_ID=AKIAFAKE" in script
    assert "NEMO_GYM_BENCH_DIR=" in script


@pytest.mark.parametrize("command", [None, "harness"])
def test_driver_bench_dir_uses_bound_path_instead_of_host_pwd(tmp_path, command):
    script = _render_command(tmp_path, command, env={"NEMO_GYM_BENCH_DIR": "runtime:PWD"})
    bench_dir = tmp_path / "jobs" / "x" / "osworld"
    assert f"NEMO_GYM_BENCH_DIR={bench_dir}" in script
    assert "NEMO_GYM_BENCH_DIR=${PWD}" not in script


def test_a_command_still_runs_prepare_first(tmp_path):
    config = SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"hsg": {"type": "slurm", "account": "acct"}},
            "driver": {
                "container": "efb:latest",
                "benchmarks": {
                    "osworld": {"prepare": {"config_paths": ["benchmarks/osworld/config.yaml"]}, "command": "harness"}
                },
            },
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(
        config, "osworld", config.driver.benchmarks["osworld"], config.compute["hsg"], tmp_path / "jobs" / "osworld"
    )

    prepare_at = script.index("gym eval prepare")
    assert prepare_at < script.index("    harness\n", prepare_at)


def test_a_multi_line_command_survives_quoting(tmp_path):
    command = "set -- harness --name 'a b'\nexec \"$@\""
    script = _render_command(tmp_path, command)

    assert "--name '\"'\"'a b'\"'\"'" in script
    assert 'exec "$@"' in script


def test_a_benchmark_cannot_set_both_command_and_run(tmp_path):
    with pytest.raises(ValueError, match="`command` replaces"):
        SubmitConfig.model_validate(
            {
                "services": {},
                "compute": {"hsg": {"type": "slurm", "account": "acct"}},
                "driver": {
                    "container": "efb:latest",
                    "benchmarks": {"osworld": {"command": "harness", "run": {"split": "benchmark"}}},
                },
                "job": {"output_path": str(tmp_path / "jobs")},
            }
        )


# ---------------------------------------------------------------------------
# node_pool placement
# ---------------------------------------------------------------------------


def _placement_config(tmp_path, services, pools):
    return SubmitConfig.model_validate(
        {
            "services": services,
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": pools}},
            "driver": {
                "container": "gym:latest",
                "benchmarks": {"b": {"run": _policy_run() if "policy" in services else {}}},
            },
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )


def _vllm(port, pool, **extra):
    return {
        "type": "vllm",
        "container": "img",
        "model": "/ckpt",
        "port": port,
        "node_pool": pool,
        **extra,
    }


_TWO_POOLS = {
    "gpu": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 4},
    "aux": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 4},
}


def _render(tmp_path, services, pools=None):
    config = _placement_config(tmp_path, services, pools or _TWO_POOLS)
    return build_sbatch_script(
        config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
    )


def test_pinned_services_take_contiguous_node_ranges(tmp_path):
    # --nodelist names each pool's hosts; --relative is only a hint Slurm can move a
    # step off (seen on a cluster run: the head landed on the worker's node). Without it both steps
    # start at node 0 and the second one shares the first one's GPUs.
    script = _render(
        tmp_path,
        {
            "policy": _vllm(8000, "gpu", tensor_parallel_size=4),
            "scorer": _vllm(8001, "aux", tensor_parallel_size=4),
        },
    )
    assert 'export GYM_POOL_GPU_NODES="$(IFS=,; echo "${gym_nodes[*]:0:1}")"' in script
    assert 'export GYM_POOL_AUX_NODES="$(IFS=,; echo "${gym_nodes[*]:1:1}")"' in script
    assert '--nodelist="${GYM_POOL_GPU_NODES}" --nodes=1 --ntasks=1' in script.split("# service: policy")[1]
    assert '--nodelist="${GYM_POOL_AUX_NODES}" --nodes=1 --ntasks=1' in script.split("# service: scorer")[1]


def test_a_pinned_single_node_service_is_not_built_as_multi_node(tmp_path):
    # The job spans two nodes, but each service owns one. Sizing them by the
    # allocation total would build both as multi-node Ray deployments.
    script = _render(
        tmp_path,
        {
            "policy": _vllm(8000, "gpu", tensor_parallel_size=4),
            "scorer": _vllm(8001, "aux", tensor_parallel_size=4),
        },
    )
    assert "ray start" not in script
    assert script.count("vllm serve") == 2


def test_an_unpinned_service_keeps_the_whole_allocation(tmp_path):
    script = _render(
        tmp_path,
        {
            "policy": {
                "type": "vllm",
                "container": "img",
                "model": "/ckpt",
                "port": 8000,
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 2,
            }
        },
    )
    policy_line = script.split("# service: policy")[1].splitlines()[1]
    assert "--nodelist" not in policy_line
    assert "--nodes=2" in policy_line


def test_the_driver_runs_on_node_0_of_a_multi_node_job(tmp_path):
    # A multi-node policy serves its API from node 0, and the driver reaches it on
    # localhost. Left unpinned, Slurm may start the driver on any node.
    script = _render(
        tmp_path,
        {
            "policy": {
                "type": "vllm",
                "container": "img",
                "model": "/ckpt",
                "port": 8000,
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 2,
            }
        },
    )
    driver_line = next(line for line in script.splitlines() if "logs/driver-$SLURM_JOB_ID.log" in line)
    assert '--nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1' in driver_line
    assert 'gym_nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))' in script


def test_a_single_node_job_places_nothing(tmp_path):
    one = {"gpu": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 4}}
    script = _render(
        tmp_path,
        {"policy": {"type": "vllm", "container": "img", "model": "/ckpt", "port": 8000, "tensor_parallel_size": 4}},
        one,
    )
    assert "--nodelist" not in script
    assert "gym_nodes=" not in script


def test_an_unknown_node_pool_is_named(tmp_path):
    with pytest.raises(ValueError, match="node_pool 'nope' does not match any node pool"):
        _placement_config(tmp_path, {"policy": _vllm(8000, "nope", tensor_parallel_size=4)}, _TWO_POOLS)


# ---------------------------------------------------------------------------
# ray services
# ---------------------------------------------------------------------------


def test_a_ray_head_blocks_so_slurm_keeps_the_step_alive():
    # `ray start` daemonises and returns; without --block the srun step exits the
    # moment the node is up and the service is torn down again.
    head, _ = _ray_commands(RayServiceConfig(type="ray", container="img"))
    assert head == 'ray start --block --head --port 6379 --node-ip-address "${GYM_RAY_ADDRESS_RAY%:*}"'


def test_a_ray_worker_joins_the_head_and_advertises_its_pools_resources():
    service = RayServiceConfig(
        type="ray", container="img", node_pools=["aux"], num_gpus=0, resources={"aux": {"extra_gpu": 4}}
    )
    _, workers = _ray_commands(service, pools={"aux": [1]})
    command = workers["ray_aux_workers"]
    assert command == (
        'ray start --block --address "$GYM_RAY_ADDRESS_RAY" --num-gpus 0 --resources=\'{"extra_gpu": 4}\''
    )


def test_a_ray_worker_drops_the_flags_ray_allows_only_on_a_head():
    service = RayServiceConfig(
        type="ray", container="img", extra_args="--include-dashboard=false --port 1 --node-manager-port=8366"
    )
    service = service.model_copy(update={"node_pools": ["aux"]})
    head, workers = _ray_commands(service, pools={"aux": [1]})
    assert workers["ray_aux_workers"] == 'ray start --block --address "$GYM_RAY_ADDRESS_RAY" --node-manager-port=8366'
    assert head.endswith("--include-dashboard=false --port 1 --node-manager-port=8366")


def test_the_old_head_and_worker_fields_are_gone():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        RayServiceConfig(type="ray", container="img", mode="worker", address="10.0.0.1:6379")


def test_a_ray_service_names_node_pools_not_a_node_pool():
    with pytest.raises(ValueError, match=r"use node_pools: \[aux\]"):
        RayServiceConfig(type="ray", container="img", node_pool="aux")


def test_ray_resources_for_a_pool_the_service_does_not_span_are_refused():
    with pytest.raises(ValueError, match="sets resources for aux, which it does not span"):
        RayServiceConfig(type="ray", container="img", node_pools=["gpu"], resources={"aux": {"extra_gpu": 4}})


def test_an_unknown_ray_node_pool_is_named(tmp_path):
    with pytest.raises(ValueError, match=r"node_pools \['nope'\] do not match any node pool"):
        _placement_config(tmp_path, {"ray": {"type": "ray", "container": "img", "node_pools": ["nope"]}}, _TWO_POOLS)


# ---------------------------------------------------------------------------
# prefill/decode disaggregation
# ---------------------------------------------------------------------------


_PD_POOLS = {
    "prefill": {"partition": "batch", "nodes": 4, "ntasks_per_node": 1, "gpus_per_node": 4},
    "decode": {"partition": "batch", "nodes": 6, "ntasks_per_node": 1, "gpus_per_node": 4},
}


def _pd_service(**overrides):
    return {
        "type": "vllm_pd",
        "container": "img",
        "model": "/ckpt",
        "served_model_name": "super35",
        "prefill": {"node_pool": "prefill", "tensor_parallel_size": 4, "number_of_instances": 4},
        "decode": {"node_pool": "decode", "tensor_parallel_size": 4, "number_of_instances": 6},
        **overrides,
    }


def _pd_services(**overrides):
    return {"policy": _pd_service(**overrides)}


def _pd_config(tmp_path, services=None, pools=None):
    return SubmitConfig.model_validate(
        {
            "services": services if services is not None else _pd_services(),
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": pools or _PD_POOLS}},
            "driver": {"container": "img", "benchmarks": {"b": {"run": _policy_run()}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )


def _pd_script(tmp_path, **kwargs):
    config = _pd_config(tmp_path, **kwargs)
    return build_sbatch_script(
        config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
    )


def _step(script, name):
    """The srun step a service renders to."""
    return script.split(f"# service: {name}\n")[1].split("\n\n")[0]


def test_each_tier_carries_its_own_kv_role(tmp_path):
    script = _pd_script(tmp_path)
    assert '"kv_role":"kv_producer"' in _step(script, "policy-prefill")
    assert '"kv_role":"kv_consumer"' in _step(script, "policy-decode")


def test_the_kv_transfer_settings_come_from_the_pd_service(tmp_path):
    services = _pd_services(kv_connector="OtherConnector", kv_load_failure_policy="recompute")
    script = _pd_script(tmp_path, services=services)
    for tier in ("policy-prefill", "policy-decode"):
        assert '"kv_connector":"OtherConnector"' in _step(script, tier)
        assert '"kv_load_failure_policy":"recompute"' in _step(script, tier)


def test_each_tier_coordinates_on_its_own_head(tmp_path):
    # Pointing both tiers at the allocation's head node would make prefill rank 0 and
    # decode rank 0 try to coordinate through the same address and port.
    script = _pd_script(tmp_path)
    assert '--data-parallel-address "${GYM_SERVICE_POLICY_PREFILL_HOST}" --data-parallel-rpc-port 13345' in _step(
        script, "policy-prefill"
    )
    assert '--data-parallel-address "${GYM_SERVICE_POLICY_DECODE_HOST}" --data-parallel-rpc-port 13346' in _step(
        script, "policy-decode"
    )


def test_the_tiers_take_separate_node_ranges(tmp_path):
    script = _pd_script(tmp_path)
    assert 'GYM_POOL_PREFILL_NODES="$(IFS=,; echo "${gym_nodes[*]:0:4}")"' in script
    assert 'GYM_POOL_DECODE_NODES="$(IFS=,; echo "${gym_nodes[*]:4:6}")"' in script
    assert '--nodelist="${GYM_POOL_PREFILL_NODES}" --nodes=4 --ntasks=4' in script
    assert '--nodelist="${GYM_POOL_DECODE_NODES}" --nodes=6 --ntasks=6' in script
    assert "#SBATCH --nodes=10" in script


def test_the_router_runs_beside_the_driver(tmp_path):
    # The driver reaches the router on localhost, so both go to node 0.
    script = _pd_script(tmp_path)
    driver = next(line for line in script.splitlines() if "logs/driver-$SLURM_JOB_ID.log" in line)
    assert '--nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1' in _step(script, "policy")
    assert '--nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1' in driver


def test_the_router_addresses_both_tier_heads(tmp_path):
    router = _step(_pd_script(tmp_path), "policy")
    assert "vllm-router" in router and "--vllm-pd-disaggregation" in router
    assert '--prefill "http://${gym_nodes[0]}:8001"' in router
    assert '--decode "http://${gym_nodes[4]}:8002"' in router


def test_a_tier_off_the_first_node_is_probed_where_it_runs(tmp_path):
    # The probe runs on the allocation's first node; decode answers on node 4.
    script = _pd_script(tmp_path)
    assert "Waiting for policy-decode at http://${gym_nodes[4]}:8002" in script
    assert "Waiting for policy-prefill at http://localhost:8001" in script
    assert "Waiting for policy at http://localhost:8000" in script


def test_each_tier_exports_its_own_nixl_side_channel(tmp_path):
    script = _pd_script(tmp_path)
    for tier, port in (("policy-prefill", 5600), ("policy-decode", 5601)):
        assert "export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)" in _step(script, tier)
        assert f"export VLLM_NIXL_SIDE_CHANNEL_PORT={port}" in _step(script, tier)


def test_the_node_list_is_resolved_for_the_router(tmp_path):
    assert 'gym_nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))' in _pd_script(tmp_path)


@pytest.mark.parametrize("per_node", [False, True], ids=["data_parallel", "server_per_node"])
def test_a_pd_service_renders_the_three_service_form_it_replaced(per_node):
    # The fixtures are the job scripts the earlier form (two tier services wired by hand to a
    # `type: router` service) rendered for SWE-bench Pro's 4 prefill + 6 decode layout.
    shape = (lambda n: {}) if per_node else (lambda n: {"number_of_instances": n})
    pd = _pd_service(
        container="vllm:img",
        server_per_node=per_node,
        prefill={
            "node_pool": "prefill",
            "tensor_parallel_size": 4,
            "extra_args": "--max-model-len 131072",
            **shape(4),
        },
        decode={
            "node_pool": "decode",
            "tensor_parallel_size": 4,
            "env": {"UCX_TLS": "lit:rc,cuda_copy"},
            "pre_command": "export NCCL_DEBUG=WARN",
            **shape(6),
        },
    )
    config = SubmitConfig.model_validate(
        {
            "services": {"policy": pd},
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _PD_POOLS}},
            "driver": {"container": "img", "benchmarks": {"swebench_pro": {"run": {}}}},
            "job": {"output_path": "/jobs"},
        }
    )
    script = build_sbatch_script(
        config,
        "swebench_pro",
        config.driver.benchmarks["swebench_pro"],
        config.compute["hsg"],
        Path("/jobs/swebench_pro"),
    )
    fixture = "pd_swebench_pro_server_per_node.sh" if per_node else "pd_swebench_pro_data_parallel.sh"
    if os.environ.get("GYM_UPDATE_GOLDEN"):
        (Path(__file__).parent / "fixtures" / fixture).write_text(script)
    assert script == (Path(__file__).parent / "fixtures" / fixture).read_text()


def test_a_pd_service_deploys_as_two_tiers_and_a_router(tmp_path):
    config = _pd_config(tmp_path)
    assert list(config.deployed_services) == ["policy-prefill", "policy-decode", "policy"]
    assert list(config.services) == ["policy"]


def test_the_tiers_inherit_the_model_and_take_the_next_ports(tmp_path):
    services = _pd_services(port=9000)
    services["policy"]["decode"] |= {"port": 9100, "model": "/other", "container": "other"}
    deployed = _pd_config(tmp_path, services=services).deployed_services
    prefill, decode = deployed["policy-prefill"], deployed["policy-decode"]
    assert (prefill.model, prefill.served_model_name, prefill.container, prefill.port) == (
        "/ckpt",
        "super35",
        "img",
        9001,
    )
    assert (decode.model, decode.served_model_name, decode.container, decode.port) == (
        "/other",
        "super35",
        "other",
        9100,
    )
    assert (prefill.health_check.port, decode.health_check.port) == (9001, 9100)


def test_decode_takes_the_nixl_port_one_above_prefills(tmp_path):
    deployed = _pd_config(tmp_path, services=_pd_services(nixl_side_channel_port=7000)).deployed_services
    assert deployed["policy-prefill"].nixl_side_channel_port == 7000
    assert deployed["policy-decode"].nixl_side_channel_port == 7001


def test_decode_data_parallel_rpc_port_follows_prefills_unless_set(tmp_path):
    services = _pd_services()
    services["policy"]["prefill"]["data_parallel_rpc_port"] = 14000
    assert _pd_config(tmp_path, services=services).deployed_services["policy-decode"].data_parallel_rpc_port == 14001
    services["policy"]["decode"]["data_parallel_rpc_port"] = 15000
    assert _pd_config(tmp_path, services=services).deployed_services["policy-decode"].data_parallel_rpc_port == 15000


def test_the_policy_model_is_the_router(tmp_path):
    run = _pd_config(tmp_path).driver.benchmarks["b"].run
    assert run["policy_base_url"] == "http://localhost:8000/v1"
    assert run["policy_model_name"] == "super35"


def test_a_pd_service_is_recorded_as_written(tmp_path):
    # The resolved config written into the job dir must load back, so the tiers stay nested.
    config = _pd_config(tmp_path)
    dumped = config.model_dump(mode="json")
    assert list(dumped["services"]) == ["policy"]
    for benchmark in dumped["driver"]["benchmarks"].values():
        benchmark["run"] = {}
    reloaded = SubmitConfig.model_validate(dumped, context={SAVED_CONFIG: True})
    assert list(reloaded.deployed_services) == ["policy-prefill", "policy-decode", "policy"]
    assert reloaded.deployed_services["policy-decode"].kv_transfer_config["kv_role"] == "kv_consumer"


def test_a_reloaded_pd_config_keeps_the_derived_tier_values_out(tmp_path):
    # Written back in, a derived value would be refused on reload or fixed at its old value.
    services = _pd_services(server_per_node=True, nixl_side_channel_port=7000)
    for tier in ("prefill", "decode"):
        services["policy"][tier]["number_of_instances"] = 1
    dumped = _pd_config(tmp_path, services=services).model_dump(mode="json")
    for tier in ("prefill", "decode"):
        derived = {"server_per_node", "nixl_side_channel_port", "kv_transfer_config"} & set(
            dumped["services"]["policy"][tier]
        )
        assert not derived
    for benchmark in dumped["driver"]["benchmarks"].values():
        benchmark["run"] = {}
    dumped["services"]["policy"]["nixl_side_channel_port"] = 8000
    decode = SubmitConfig.model_validate(dumped, context={SAVED_CONFIG: True}).deployed_services["policy-decode"]
    assert (decode.nixl_side_channel_port, decode.server_per_node) == (8001, True)


def test_a_tiers_missing_mount_is_named_by_its_path_in_the_config(tmp_path):
    services = _pd_services()
    services["policy"]["decode"]["mounts"] = [f"{tmp_path / 'nonexistent'}:/ckpt"]
    with pytest.raises(ValueError, match=r"services\.policy\.decode"):
        _validate_mounts(_pd_config(tmp_path, services=services), LocalConnection())


@pytest.mark.parametrize("tier", ["prefill", "decode"])
@pytest.mark.parametrize("field", ["nixl_side_channel_port", "server_per_node"])
def test_service_wide_settings_are_refused_on_a_tier(tmp_path, tier, field):
    services = _pd_services()
    services["policy"][tier][field] = 1
    with pytest.raises(ValueError, match=f"{field} is set on the {tier} tier. Set it on the vllm_pd service itself"):
        _pd_config(tmp_path, services=services)


def test_tiers_sharing_a_data_parallel_rpc_port_are_refused(tmp_path):
    services = _pd_services()
    services["policy"]["decode"]["data_parallel_rpc_port"] = 13345
    with pytest.raises(ValueError, match="'policy-prefill' and 'policy-decode' share data_parallel_rpc_port 13345"):
        _pd_config(tmp_path, services=services)


def test_a_tier_without_a_node_pool_is_refused_when_the_pools_do_not_say_their_gpus(tmp_path):
    services = _pd_services()
    del services["policy"]["prefill"]["node_pool"]
    pools = {name: {k: v for k, v in pool.items() if k != "gpus_per_node"} for name, pool in _PD_POOLS.items()}
    with pytest.raises(ValueError, match="'policy-prefill' is a prefill/decode tier without a node_pool"):
        _pd_config(tmp_path, services=services, pools=pools)


def test_tiers_without_a_node_pool_are_packed_onto_nodes_of_their_own(tmp_path):
    services = _pd_services()
    del services["policy"]["prefill"]["node_pool"]
    del services["policy"]["decode"]["node_pool"]
    config = _pd_config(tmp_path, services=services)
    plan = plan_slurm(config, config.compute["hsg"])
    prefill, decode = plan.component("policy/prefill"), plan.component("policy/decode")
    assert set(prefill.nodes).isdisjoint(decode.nodes)
    script = _pd_script(tmp_path, services=services)
    router = _step(script, "policy")
    assert f'--prefill "http://${{gym_nodes[{prefill.nodes[0]}]}}:8001"' in router
    assert f'--decode "http://${{gym_nodes[{decode.nodes[0]}]}}:8002"' in router


def test_a_tier_on_an_unknown_pool_is_refused(tmp_path):
    services = _pd_services()
    services["policy"]["decode"]["node_pool"] = "nope"
    with pytest.raises(ValueError, match="'policy-decode' node_pool 'nope' does not match any node pool"):
        _pd_config(tmp_path, services=services)


def test_a_missing_tier_is_refused(tmp_path):
    services = _pd_services()
    del services["policy"]["decode"]
    with pytest.raises(ValueError, match=r"services\.policy\.vllm_pd\.decode\n  Field required"):
        _pd_config(tmp_path, services=services)


def test_a_tier_name_already_taken_is_refused(tmp_path):
    services = _pd_services()
    services["policy-decode"] = {"type": "vllm", "container": "img", "model": "/j", "node_pool": "decode"}
    with pytest.raises(ValueError, match="deploys its tiers as policy-prefill, policy-decode, but services already"):
        _pd_config(tmp_path, services=services)


@pytest.mark.parametrize("field", ["kv_role", "kv_connector", "kv_load_failure_policy"])
def test_kv_settings_are_not_accepted_on_a_tier(tmp_path, field):
    # The P/D service sets each tier's role and owns the connector settings.
    services = _pd_services()
    services["policy"]["prefill"][field] = "x"
    with pytest.raises(ValueError, match=f"prefill.{field}\n  Extra inputs are not permitted"):
        _pd_config(tmp_path, services=services)


def test_tier_only_settings_are_not_accepted_on_a_plain_vllm_service(tmp_path):
    services = {"policy": {"type": "vllm", "container": "img", "model": "/ckpt", "nixl_side_channel_port": 1}}
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _pd_config(tmp_path, services=services)


def test_a_router_away_from_the_driver_is_refused(tmp_path):
    # driver.policy_model reaches the router over localhost, and the driver runs on
    # the allocation's first node.
    with pytest.raises(ValueError, match="reaches it over localhost"):
        _pd_config(tmp_path, services=_pd_services(node_pool="decode"))


def test_an_empty_kv_config_renders_no_kv_transfer_flag():
    # `--kv-transfer-config '{}'` would start a tier with no KV role at all.
    tier = VllmPDTierConfig(
        type="vllm",
        container="img",
        model="/ckpt",
        nixl_side_channel_port=5600,
        server_per_node=False,
        kv_transfer_config={},
    )
    assert tier._kv_transfer_flag() == ""


def test_a_plain_vllm_service_gets_no_kv_transfer_config(tmp_path):
    services = {
        "policy": {"type": "vllm", "container": "img", "model": "/ckpt", "port": 8000, "tensor_parallel_size": 4}
    }
    pools = {"gpu": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 4}}
    config = SubmitConfig.model_validate(
        {
            "services": services,
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": pools}},
            "driver": {"container": "img", "benchmarks": {"b": {"run": _policy_run()}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(
        config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
    )
    assert "--kv-transfer-config" not in script
    assert "VLLM_NIXL_SIDE_CHANNEL" not in script
    assert "gym_nodes=" not in script


def _comet_like(tmp_path, pools=None, **ray):
    return _render(
        tmp_path,
        {
            "policy": _vllm(8000, "gpu", tensor_parallel_size=4),
            "ray": {
                "type": "ray",
                "container": "img",
                "node_pools": ["gpu", "aux"],
                "port": 6380,
                "resources": {"aux": {"extra_gpu": 4}},
                **ray,
            },
        },
        pools,
    )


def test_a_ray_service_starts_its_head_beside_the_driver(tmp_path):
    script = _comet_like(tmp_path)
    assert 'export GYM_RAY_ADDRESS_RAY="$(getent hosts ${gym_nodes[0]}' in script
    assert ':6380"' in script
    head = script.split("# service: ray\n")[1].split("\n\n")[0]
    assert '--nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1' in head
    assert '--head --port 6380 --node-ip-address "${GYM_RAY_ADDRESS_RAY%:*}"' in head
    # The head's own pool advertises nothing here, so it offers no extra_gpu.
    assert "extra_gpu" not in head


def test_every_other_spanned_node_joins_as_a_worker(tmp_path):
    pools = {**_TWO_POOLS, "aux": {**_TWO_POOLS["aux"], "nodes": 2}}
    script = _comet_like(tmp_path, pools)
    assert 'export GYM_RAY_RAY_AUX_WORKERS="$(IFS=,; echo "${gym_nodes[*]:1:2}")"' in script
    # The gpu pool's only node is the head, so it gets no worker step.
    assert "GYM_RAY_RAY_GPU_WORKERS" not in script
    workers = script.split("# service: ray_aux_workers\n")[1].split("\n\n")[0]
    assert '--nodelist="${GYM_RAY_RAY_AUX_WORKERS}" --nodes=2 --ntasks=2' in workers
    assert '--address "$GYM_RAY_ADDRESS_RAY"' in workers
    assert "extra_gpu" in workers


def test_a_ray_service_runs_every_step_in_its_one_container(tmp_path):
    script = _comet_like(tmp_path, container="ray-img:1", mounts=["/x:/x"], pre_command="setup")
    for name in ("ray", "ray_aux_workers"):
        step = script.split(f"# service: {name}\n")[1].split("\n\n")[0]
        assert "--container-image=ray-img:1" in step
        assert "--container-mounts=/x:/x" in step
        assert "setup" in step


def test_a_worker_waits_for_the_head_after_its_own_setup(tmp_path):
    script = _comet_like(tmp_path, pre_command="install-ray")
    workers = script.split("# service: ray_aux_workers\n")[1].split("\n\n")[0]
    assert workers.index("install-ray") < workers.index("until ray status") < workers.index("exec ray start")


def test_the_ray_head_follows_the_driver_to_a_later_pool(tmp_path):
    config = SubmitConfig.model_validate(
        {
            "services": {
                "policy": _vllm(8000, "aux", tensor_parallel_size=4),
                "ray": {"type": "ray", "container": "img", "node_pools": ["gpu", "aux"]},
            },
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
            "driver": {"container": "gym:latest", "benchmarks": {"b": {"run": _policy_run()}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "b")
    assert '--nodelist="${gym_nodes[1]}"' in script.split("# service: ray\n")[1].split("\n\n")[0]
    assert 'export GYM_RAY_ADDRESS_RAY="$(getent hosts ${gym_nodes[1]}' in script
    assert 'export GYM_RAY_RAY_GPU_WORKERS="$(IFS=,; echo "${gym_nodes[*]:0:1}")"' in script
    assert "GYM_RAY_RAY_AUX_WORKERS" not in script


def test_a_single_node_ray_service_is_just_a_head(tmp_path):
    one = {"gpu": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 4}}
    script = _render(tmp_path, {"ray": {"type": "ray", "container": "img", "node_pools": ["gpu"]}}, one)
    assert "_workers" not in script
    assert "--nodelist" not in script
    assert 'export GYM_RAY_ADDRESS_RAY="$(getent hosts ${gym_nodes[0]}' in script


def test_a_rendered_ray_service_is_valid_bash(tmp_path):
    script = _comet_like(tmp_path, pre_command="echo 'quoted'", extra_args="--temp-dir=/tmp/ray-$SLURM_JOB_ID")
    result = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_the_driver_goes_to_the_policys_node_when_services_are_pinned(tmp_path):
    # The driver reaches the policy on localhost. Unpinned, Slurm put it on the aux
    # node of a real two-node job, where neither the policy nor a local raylet was.
    config = SubmitConfig.model_validate(
        {
            "services": {
                "scorer": _vllm(8001, "gpu", tensor_parallel_size=4),
                "policy": _vllm(8000, "aux", tensor_parallel_size=4),
            },
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
            "driver": {"container": "gym:latest", "benchmarks": {"b": {"run": _policy_run()}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "b")
    driver = next(line for line in script.splitlines() if "--output=logs/driver-$SLURM_JOB_ID.log" in line)
    assert '--nodelist="${gym_nodes[1]}" --nodes=1 --ntasks=1' in driver


def _per_node_services():
    services = _pd_services(server_per_node=True)
    for tier in ("prefill", "decode"):
        services["policy"][tier]["number_of_instances"] = 1
    return services


def test_a_per_node_tier_runs_one_plain_server_on_every_node(tmp_path):
    # One srun over the pool, each task a standalone server: no data-parallel ranks.
    script = _pd_script(tmp_path, services=_per_node_services())
    prefill = _step(script, "policy-prefill")
    assert '--nodelist="${GYM_POOL_PREFILL_NODES}" --nodes=4 --ntasks=4' in prefill
    assert "vllm serve /ckpt --port 8001 --tensor-parallel-size 4" in prefill
    assert "--data-parallel" not in prefill and "--headless" not in prefill


def test_the_router_lists_every_node_of_a_per_node_tier(tmp_path):
    router = _step(_pd_script(tmp_path, services=_per_node_services()), "policy")
    assert [f'--prefill "http://${{gym_nodes[{i}]}}:8001"' in router for i in range(4)] == [True] * 4
    assert [f'--decode "http://${{gym_nodes[{i}]}}:8002"' in router for i in range(4, 10)] == [True] * 6
    assert "gym_nodes[10]" not in router


def test_a_router_that_starts_after_its_components_waits_for_every_node_of_a_per_node_tier(tmp_path):
    services = _per_node_services()
    services["policy"]["health_check"] = {"start": "after_components"}
    script = _pd_script(tmp_path, services=services)
    router = script.index("# service: policy\n")
    assert [script.index(f"Wait for policy-prefill-node{i}") < router for i in range(1, 4)] == [True] * 3
    assert [script.index(f"Wait for policy-decode-node{i}") < router for i in range(1, 6)] == [True] * 5


def test_a_per_node_tier_is_sized_as_one_node(tmp_path):
    # TP4 on a 4-GPU node fills it; judged against the pool total it would warn of idle GPUs.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _pd_config(tmp_path, services=_per_node_services())


def test_server_per_node_needs_one_instance(tmp_path):
    services = _per_node_services()
    services["policy"]["prefill"]["number_of_instances"] = 4
    with pytest.raises(ValueError, match="number_of_instances must be 1"):
        _pd_config(tmp_path, services=services)


def test_an_unpinned_service_in_a_multi_node_job_runs_on_one_node(tmp_path):
    # Without a node count srun starts the router on every node, and each copy
    # tries to bind the hostname the batch script resolved on the first one.
    router = _step(_pd_script(tmp_path, services=_per_node_services()), "policy")
    assert router.count("--nodes=1 --ntasks=1") == 1


def test_the_router_answers_on_localhost(tmp_path):
    # driver.policy_model and the health probe both call http://localhost:<port>;
    # binding $(hostname) would leave nothing listening there.
    router = _step(_pd_script(tmp_path), "policy")
    assert "--host 0.0.0.0" in router and "$(hostname)" not in router


def test_a_routable_policy_address_is_written_in_the_policy_node(tmp_path):
    # An agent in a remote sandbox cannot reach the driver's localhost.
    node = {"responses_api_models": {"openai_model": {"openai_base_url": "http://${oc.env:HEAD_NODE_IP}:8000/v1"}}}
    config = SubmitConfig.model_validate(
        {
            "services": _per_node_services(),
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _PD_POOLS}},
            "driver": {"container": "img", "benchmarks": {"b": {"run": {"policy_model": node}}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    run = config.driver.benchmarks["b"].run
    assert run["policy_model"] == node
    assert config.driver.benchmarks["b"].policy_model_type is None
    assert run.get("policy_base_url") is None


# ---------------------------------------------------------------------------
# health probes
# ---------------------------------------------------------------------------


def _driver_on_aux(tmp_path, services):
    config = SubmitConfig.model_validate(
        {
            "services": {"policy": _vllm(8000, "aux", tensor_parallel_size=4), **services},
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
            "driver": {"container": "gym:latest", "benchmarks": {"b": {"run": _policy_run()}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    return build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "b")


_RAY_WITH_PROBE = {
    "type": "ray",
    "container": "img",
    "node_pools": ["gpu", "aux"],
    "health_check": {"port": 8011, "path": "/"},
}


_TRACED_OTEL = {"endpoint": "https://otlp.example.com", "service_name": "svc", "vllm_traces": True}


def _traced_script(tmp_path, services, pools, policy="policy"):
    config = SubmitConfig.model_validate(
        {
            "services": services,
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": pools}},
            "driver": {"container": "gym:latest", "benchmarks": {"b": {"run": _policy_run(policy)}}},
            "job": {"output_path": str(tmp_path / "jobs")},
            "otel": _TRACED_OTEL,
        }
    )
    return build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "b")


_TRACES_FLAG = "--otlp-traces-endpoint http://localhost:${GYM_OTEL_HTTP_PORT}/v1/traces"
_UNPINNED_JUDGE = {"type": "vllm", "container": "img", "model": "/j", "port": 9000}


def test_vllm_traces_follow_the_collector_to_a_later_pool_and_skip_the_unpinned_api_on_node_0(tmp_path):
    # Policy pinned to the second pool: driver and collector sit on node 1. The unpinned judge spans
    # the allocation and answers on node 0, where this job has no collector.
    script = _traced_script(
        tmp_path, {"policy": _vllm(8000, "aux", tensor_parallel_size=4), "judge": _UNPINNED_JUDGE}, _TWO_POOLS
    )
    assert _TRACES_FLAG in _step(script, "policy")
    assert _TRACES_FLAG not in _step(script, "judge")
    assert "Waiting for judge at http://localhost:9000" in script


def test_vllm_traces_reach_only_the_apis_the_plan_put_beside_the_collector(tmp_path):
    script = _traced_script(
        tmp_path, {"policy": _vllm(8000, "gpu", tensor_parallel_size=4), "judge": _UNPINNED_JUDGE}, _TWO_POOLS
    )
    assert _TRACES_FLAG in _step(script, "policy")
    # The judge fills the second node, away from the collector on the policy's node.
    assert _TRACES_FLAG not in _step(script, "judge")


def test_vllm_traces_skip_a_tier_with_one_server_per_node(tmp_path):
    # One API per pool node: a localhost endpoint would reach the collector from one node only.
    script = _traced_script(tmp_path, _per_node_services(), _PD_POOLS)
    assert _TRACES_FLAG not in _step(script, "policy-prefill")
    assert _TRACES_FLAG not in _step(script, "policy-decode")


def test_vllm_traces_skip_multi_node_ray_serve_but_trace_single_node_ray_serve(tmp_path):
    two_nodes = {"gpu": {"partition": "batch", "nodes": 2, "ntasks_per_node": 1, "gpus_per_node": 1}}
    one_node = {"gpu": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 2}}
    serve = {"type": "vllm", "container": "img", "model": "/ckpt", "port": 8000, "use_ray_serve": True}
    assert _TRACES_FLAG not in _step(
        _traced_script(tmp_path, {"policy": {**serve, "number_of_instances": 2}}, two_nodes), "policy"
    )
    # The gateway's command is double-quoted with its variables escaped; the gateway expands the port itself.
    assert _TRACES_FLAG.replace("$", "\\$") in _step(_traced_script(tmp_path, {"policy": serve}, one_node), "policy")


def test_a_pinned_service_on_a_later_pool_is_probed_where_it_runs(tmp_path):
    # The probe runs on node 0; the aux pool's service answers on node 1.
    script = _render(tmp_path, {"policy": _vllm(8000, "gpu"), "scorer": _vllm(8001, "aux")})
    assert "Waiting for scorer at http://${gym_nodes[1]}:8001" in script
    assert "Waiting for policy at http://localhost:8000" in script


def test_a_ray_head_is_probed_beside_a_non_zero_driver_node(tmp_path):
    script = _driver_on_aux(tmp_path, {"ray": _RAY_WITH_PROBE})
    assert "Waiting for ray at http://${gym_nodes[1]}:8011" in script


def test_the_collector_is_probed_beside_a_non_zero_driver_node(tmp_path):
    script = _driver_on_aux(tmp_path, {})
    assert "Waiting for otel_collector at http://${gym_nodes[1]}:${GYM_OTEL_HEALTH_PORT}" in script


def test_the_collector_is_stopped_on_its_own_node_beside_a_non_zero_driver_node(tmp_path):
    # pkill sees only the node it runs on, and the batch script runs on node 0.
    stop = next(line for line in _driver_on_aux(tmp_path, {}).splitlines() if "pkill -TERM" in line)
    assert stop.startswith('srun --overlap --nodelist="${gym_nodes[1]}" --nodes=1 --ntasks=1 pkill -TERM ')
    assert stop.endswith(" || true")


def test_services_on_node_0_are_probed_locally(tmp_path):
    script = _render(tmp_path, {"policy": _vllm(8000, "gpu", tensor_parallel_size=4), "ray": _RAY_WITH_PROBE})
    assert "Waiting for ray at http://localhost:8011" in script
    assert "Waiting for policy at http://localhost:8000" in script


def test_an_unpinned_multi_node_service_is_probed_on_node_0(tmp_path):
    # It spans the allocation and serves its API from node 0, where the probe runs.
    script = _driver_on_aux(tmp_path, {"judge": {"type": "vllm", "container": "img", "model": "/j", "port": 9000}})
    assert "Waiting for judge at http://localhost:9000" in script


def test_an_unpinned_service_is_probed_on_the_drivers_node(tmp_path):
    # The probe runs on node 0, but an unpinned single-node service runs beside the
    # driver, here on the decode pool's first node.
    config = _pd_config(tmp_path)
    config.driver.benchmarks["b"].policy_service = "policy-decode"
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "b")
    assert '--nodelist="${gym_nodes[4]}"' in _step(script, "policy")
    assert "Waiting for policy at http://${gym_nodes[4]}:8000" in script


def test_a_ray_head_on_node_0_is_probed_locally(tmp_path):
    ray = {
        "type": "ray",
        "container": "img",
        "node_pools": ["gpu", "aux"],
        "health_check": {"port": 8011, "path": "/"},
    }
    script = _render(tmp_path, {"policy": _vllm(8000, "gpu", tensor_parallel_size=4), "ray": ray})
    assert "Waiting for ray at http://localhost:8011" in script


@pytest.mark.parametrize("inherited_target", [None, "/opt/nemo_gym_venv"])
def test_driver_sync_targets_its_checkout_venv(tmp_path, monkeypatch, inherited_target):
    """A container's explicit uv target must not override the freshly activated driver venv."""
    if inherited_target is None:
        monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", inherited_target)
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/activate").write_text(f'export VIRTUAL_ENV="{venv}"\n')
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/bash\nprintf "%s\\n" "${UV_PROJECT_ENVIRONMENT:-unset}" "$@"\n')
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:" + os.environ["PATH"])
    body = shlex.split(render_driver_entrypoint("https://github.com/NVIDIA-NeMo/gym", "main", None))[2]
    activation = body.index("source .venv/bin/activate")
    sync_line = next(line for line in body[activation:].splitlines() if "uv sync --locked" in line)
    end = body.index(sync_line, activation) + len(sync_line)
    result = subprocess.run(
        ["bash", "-c", body[activation:end]], cwd=tmp_path, check=True, capture_output=True, text=True
    )
    assert result.stdout.splitlines()[:3] == [str(venv), "sync", "--locked"]
    assert os.environ.get("UV_PROJECT_ENVIRONMENT") == inherited_target


_PIN_BEFORE_THE_EXTRAS = '[project]\nname = "gym"\n\n[project.optional-dependencies]\ntelemetry = []\nvllm = []\n'
_PIN_WITH_THE_EXTRAS = _PIN_BEFORE_THE_EXTRAS + "mlflow = []\nray = []\n"


@pytest.mark.parametrize(
    ("pyproject", "kept", "dropped"),
    [
        (_PIN_WITH_THE_EXTRAS, "--extra telemetry --extra mlflow --extra ray", []),
        (_PIN_BEFORE_THE_EXTRAS, "--extra telemetry", ["mlflow", "ray"]),
    ],
    ids=["every_requested_extra_declared", "mlflow_and_ray_not_declared"],
)
def test_the_driver_install_asks_uv_only_for_the_extras_the_checkout_declares(tmp_path, pyproject, kept, dropped):
    """uv sync errors on an extra the checkout does not define, and a pin from before `ray` and `mlflow` became extras
    defines neither."""
    body = shlex.split(
        render_driver_entrypoint("https://github.com/NVIDIA-NeMo/gym", "main", None, extras=("telemetry", "mlflow"))
    )[2]
    block = body[body.index("_gym_declared_extras()") : body.index("UV_PROJECT_ENVIRONMENT=")]
    (tmp_path / "pyproject.toml").write_text(pyproject)
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + block + 'printf %s "$_gym_sync_extras"'],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin"},
    )
    assert result.stdout == kept
    assert [name for name in ("mlflow", "ray") if f"defines no '{name}' extra" in result.stderr] == dropped


@pytest.fixture
def pool_size():
    return 4


@pytest.fixture
def per_node_config(tmp_path, pool_size):
    def build(**overrides):
        service = {
            "type": "vllm",
            "container": "img",
            "model": "/ckpt",
            "served_model_name": "hy4",
            "node_pool": "gpu",
            "tensor_parallel_size": 4,
            "server_per_node": True,
            **overrides,
        }
        pool = {"partition": "batch", "nodes": pool_size, "ntasks_per_node": 1, "gpus_per_node": 4}
        return SubmitConfig.model_validate(
            {
                "services": {"policy": service},
                "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": {"gpu": pool}}},
                "driver": {"container": "img", "benchmarks": {"b": {"run": {}}}},
                "job": {"output_path": str(tmp_path / "jobs")},
            }
        )

    return build


@pytest.fixture
def render_per_node_script(tmp_path):
    def render(config):
        return build_sbatch_script(
            config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
        )

    return render


@pytest.fixture
def per_node_script(per_node_config, render_per_node_script):
    return render_per_node_script(per_node_config())


def test_a_per_node_vllm_service_starts_one_single_node_server_on_every_pool_node(per_node_script, pool_size):
    step = _step(per_node_script, "policy")
    assert f'--nodelist="${{GYM_POOL_GPU_NODES}}" --nodes={pool_size} --ntasks={pool_size}' in step
    assert "vllm serve /ckpt --port 8000 --tensor-parallel-size 4" in step
    assert "ray" not in step and "--headless" not in step


def test_without_server_per_node_the_service_is_one_engine_on_the_nodes_it_needs(
    per_node_config, render_per_node_script
):
    config = per_node_config(server_per_node=False)
    script = render_per_node_script(config)
    step = _step(script, "policy")
    # TP4 fits one 4-GPU node, so it takes one node of the pool and leaves the others free.
    assert "ray symmetric-run" not in step and "vllm serve /ckpt --port 8000" in step
    assert '--nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1' in step
    assert "GYM_POOL_GPU_NODE_" not in script and "policy-node" not in script
    assert "+policy_base_url=http://localhost:8000/v1" in script


def test_a_per_node_service_is_not_reported_as_leaving_gpus_idle(per_node_config):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*so submit bound the only model service")
        per_node_config()


def test_every_node_of_a_per_node_service_is_probed_where_it_runs(per_node_script, pool_size):
    assert "Waiting for policy at http://localhost:8000" in per_node_script
    for node in range(1, pool_size):
        assert f"Waiting for policy-node{node} at http://${{gym_nodes[{node}]}}:8000" in per_node_script
    assert "policy-node0" not in per_node_script


def test_a_per_node_service_exports_every_pool_node_to_the_driver(per_node_script, pool_size):
    for node in range(pool_size):
        assert f'export GYM_POOL_GPU_NODE_{node}="${{gym_nodes[{node}]}}"' in per_node_script


def test_a_per_node_service_names_the_variable_and_url_of_each_node(per_node_config, pool_size):
    config = per_node_config()
    service = config.services["policy"]
    assert service.node_host_var(2) == "GYM_POOL_GPU_NODE_2"
    assert service.node_urls(2) == [
        "http://${oc.env:GYM_POOL_GPU_NODE_0}:8000/v1",
        "http://${oc.env:GYM_POOL_GPU_NODE_1}:8000/v1",
    ]
    assert config.driver.benchmarks["b"].run["policy_base_url"] == service.node_urls(pool_size)


def test_the_driver_resolves_the_policy_url_list_to_the_pool_hosts(per_node_script, pool_size, monkeypatch):
    token = re.search(r"'(\+policy_base_url=[^']*)'", per_node_script).group(1)
    for node in range(pool_size):
        monkeypatch.setenv(f"GYM_POOL_GPU_NODE_{node}", f"host{node}")
    override = OverridesParser.create().parse_overrides([token])[0]
    config = OmegaConf.create({"policy_base_url": override.value(), "model": {"base_url": "${policy_base_url}"}})
    assert OmegaConf.to_container(config, resolve=True)["model"]["base_url"] == [
        f"http://host{node}:8000/v1" for node in range(pool_size)
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"node_pool": None}, "has no node_pool"),
        ({"number_of_instances": 4}, "number_of_instances must be 1"),
        ({"use_ray_serve": True}, "drop use_ray_serve"),
    ],
    ids=["no_pool", "several_instances", "ray_serve"],
)
def test_a_per_node_service_refuses_a_setting_that_leaves_one_server_per_node_undefined(
    per_node_config, overrides, message
):
    with pytest.raises(ValueError, match=message):
        per_node_config(**overrides)


def test_a_prefill_decode_tier_still_cannot_set_server_per_node(tmp_path):
    services = _pd_services()
    services["policy"]["prefill"]["server_per_node"] = True
    with pytest.raises(ValueError, match="Set it on the vllm_pd service itself"):
        _pd_config(tmp_path, services=services)


def _run_job_script(
    tmp_path, *, service: str, driver: str, name: str = "vllm_model", prelude: str = "", exports: bool = False
) -> subprocess.CompletedProcess:
    """Run a rendered job.sh with a fake `srun` on PATH: the `name` service step runs `service`, the driver `driver`.

    `prelude` is bash put after the shebang line, for a test that needs to hook the script's own commands.
    """
    config = SubmitConfig.model_validate(
        {
            "services": {name: {"type": "vllm", "container": "vllm:latest", "model": "org/model"}},
            "compute": {"cluster": {"type": "slurm", "account": "acct"}},
            "driver": {"container": "gym:latest", "benchmarks": {"b": {"run": {}}}},
            "job": {"output_path": str(tmp_path), **({"export": {"evalrdl": {}}} if exports else {})},
            "otel": {"enabled": False},
        }
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["cluster"], tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fakes = {"srun": f'case "$*" in *logs/driver-*) {driver} ;; *) {service} ;; esac', "curl": "exit 0"}
    for binary, body in fakes.items():
        (bin_dir / binary).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / binary).chmod(0o755)
    shebang, _, rest = script.partition("\n")
    (tmp_path / "job.sh").write_text(f"{shebang}\n{prelude}{rest}")
    # A file, not a pipe: a service still running when the script exits would hold a pipe open.
    with (tmp_path / "job.out").open("w") as out:
        process = subprocess.Popen(
            ["bash", "job.sh"],
            stdout=out,
            stderr=subprocess.STDOUT,
            cwd=tmp_path,
            env={"PATH": f"{bin_dir}:/usr/bin:/bin", "SLURM_JOB_ID": "1"},
            start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=60)
        finally:
            # Slurm stops the steps a job leaves running; here the fake steps are killed with the job's group.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    return subprocess.CompletedProcess(["job.sh"], returncode, (tmp_path / "job.out").read_text())


def test_a_service_that_exits_mid_run_ends_the_job_and_names_the_service(tmp_path):
    # The service passes its health check and dies 1 s in; the driver alone would run for 10 minutes.
    result = _run_job_script(
        tmp_path,
        service="sleep 1; exit 3",
        driver="trap 'echo driver got TERM; exit 143' TERM; sleep 600 & wait",
    )

    assert result.returncode == 1
    assert "service vllm_model exited (status 3) while the driver was running" in result.stdout
    assert "driver got TERM" in result.stdout


def test_the_driver_exit_code_stands_when_the_driver_finishes_first(tmp_path):
    result = _run_job_script(tmp_path, service="exec sleep 600", driver="exit 7")

    assert result.returncode == 7
    assert "exited" not in result.stdout


# What the export tail does once the evaluation has succeeded, as the fake driver step: it creates the marker.
_EVALUATION_SUCCEEDED = 'sleep 0.3; : > "$GYM_EVAL_SUCCEEDED_MARKER"'


def test_a_service_lost_after_the_evaluation_succeeded_does_not_end_the_exports(tmp_path):
    # The evaluation is done at 0.3 s and the service dies at 1 s. The watch loop polls every 5 s, so the export has
    # to run past that: it ends at 7.3 s, and only the second poll (at 5 s) finds the service gone.
    result = _run_job_script(
        tmp_path,
        service="sleep 1; exit 3",
        driver=f"{_EVALUATION_SUCCEEDED}; trap 'echo driver got TERM; exit 143' TERM; sleep 7; exit 0",
        exports=True,
    )

    assert result.returncode == 0
    assert "driver got TERM" not in result.stdout
    assert "while the driver was running" not in result.stdout
    assert list(tmp_path.glob("eval.succeeded.*")) == [tmp_path / "eval.succeeded.1"]


def test_the_status_of_the_driver_stands_when_a_service_is_lost_after_the_evaluation_succeeded(tmp_path):
    result = _run_job_script(
        tmp_path,
        service="sleep 1; exit 3",
        driver=f"{_EVALUATION_SUCCEEDED}; sleep 7; exit 5",
        exports=True,
    )

    # As above, the driver outlives the 5 s poll that finds the service gone; its own status is the job's.
    assert result.returncode == 5


def test_a_service_lost_before_the_evaluation_succeeded_still_ends_the_job_even_with_exports(tmp_path):
    result = _run_job_script(
        tmp_path,
        service="sleep 1; exit 3",
        driver="trap 'echo driver got TERM; exit 143' TERM; sleep 600 & wait",
        exports=True,
    )

    assert result.returncode == 1
    assert "service vllm_model exited (status 3) while the driver was running" in result.stdout
    assert "driver got TERM" in result.stdout


def test_the_marker_of_an_earlier_attempt_does_not_stop_the_supervision_of_this_one(tmp_path):
    # An earlier attempt (job id 0) left its marker behind; this one is job 1.
    (tmp_path / "eval.succeeded.0").write_text("")

    result = _run_job_script(
        tmp_path,
        service="sleep 1; exit 3",
        driver="trap 'echo driver got TERM; exit 143' TERM; sleep 600 & wait",
        exports=True,
    )

    assert result.returncode == 1
    assert "driver got TERM" in result.stdout


def test_a_driver_without_exports_has_no_marker_and_is_supervised_as_before(tmp_path):
    result = _run_job_script(
        tmp_path,
        service="sleep 1; exit 3",
        driver="trap 'echo driver got TERM; exit 143' TERM; sleep 600 & wait",
    )

    assert result.returncode == 1
    # No marker is defined or passed to the driver: the watcher only ever sees it unset.
    assert "GYM_EVAL_SUCCEEDED_MARKER=" not in (tmp_path / "job.sh").read_text()


# Puts the reviewer's race window in one place: the watch loop has just seen the driver alive, and both the driver
# and the service end before it checks the service. On that first service check, the wrapper releases both fake
# steps, waits until both have exited, then lets `kill` answer: the service is dead.
_DRIVER_AND_SERVICE_END_TOGETHER = """\
kill() {
    if [[ "${FUNCNAME[1]}" == _gym_run_driver && "$1" == -0 && "$2" != "$_gym_driver_pid" && ! -e go ]]; then
        : > go
        while builtin kill -0 "$_gym_driver_pid" 2>/dev/null || builtin kill -0 "$2" 2>/dev/null; do :; done
    fi
    builtin kill "$@"
}
"""


def test_a_driver_that_ends_as_its_service_ends_keeps_its_own_status(tmp_path):
    wait_for_go = "until [ -e go ]; do sleep 0.1; done"
    result = _run_job_script(
        tmp_path,
        service=f"{wait_for_go}; exit 3",
        driver=f"{wait_for_go}; exit 0",
        prelude=_DRIVER_AND_SERVICE_END_TOGETHER,
    )

    assert (tmp_path / "go").exists()
    assert result.returncode == 0
    assert "while the driver was running" not in result.stdout


def test_ray_workers_are_watched_and_the_collector_is_not(tmp_path):
    script = _driver_on_aux(tmp_path, {"ray": _RAY_WITH_PROBE})
    watch = script[script.index("_gym_run_driver() {") : script.index("\n_gym_run_driver\n")]
    assert "OTEL_COLLECTOR_PID=$!" in script
    assert re.findall(r"_gym_service_exited (\S+) ", watch) == ["policy", "ray", "ray_gpu_workers"]


def test_a_service_named_driver_is_watched_apart_from_the_driver(tmp_path):
    # Its launcher PID is DRIVER_PID; the driver's own PID must not overwrite it. The fake srun tells the two apart by the
    # case-sensitive log name: logs/DRIVER-... is the service, logs/driver-... the driver.
    result = _run_job_script(
        tmp_path,
        service="sleep 1; exit 3",
        driver="trap 'echo driver got TERM; exit 143' TERM; sleep 600 & wait",
        name="DRIVER",
    )

    assert result.returncode == 1
    assert "service DRIVER exited (status 3) while the driver was running" in result.stdout
    assert "driver got TERM" in result.stdout


def test_one_task_exiting_ends_its_service_step_and_the_driver_step_is_unchanged(tmp_path):
    # A multi-task service (a vllm_pd tier, a Ray worker pool) must not outlive one of its tasks, whatever the cluster's
    # KillOnBadExit and WaitTime defaults; the driver and OTel collector steps (its stop included) keep Slurm's defaults.
    script = _driver_on_aux(tmp_path, {"ray": _RAY_WITH_PROBE})
    steps = [line for line in script.splitlines() if "srun --overlap" in line]
    driver_steps = [line for line in steps if "logs/driver-" in line]
    collector_steps = [
        line
        for line in steps
        if "logs/otel_collector-" in line or " pkill -TERM " in line or line.lstrip().startswith("GYM_OTEL_PORT_BASE=")
    ]
    service_steps = [line for line in steps if line not in driver_steps and line not in collector_steps]

    assert service_steps and driver_steps
    assert all(" --kill-on-bad-exit=1 --wait=1 " in line for line in service_steps)
    assert not any("--kill-on-bad-exit" in line or " --wait=" in line for line in driver_steps + collector_steps)


@pytest.mark.parametrize("planted", ["symlink", "group-writable"])
def test_a_private_uv_entrypoint_never_uses_a_shared_cache_dir_it_does_not_own_privately(
    tmp_path: Path, planted: str
) -> None:
    # A predictable shared name could be created first by another user; then the reader would run a planted
    # Python or install from a planted cache entry. It keeps its cache in its own temporary directory instead.
    shared_tmp, elsewhere = tmp_path / "shared-tmp", tmp_path / "elsewhere"
    shared_tmp.mkdir()
    elsewhere.mkdir()
    cache = shared_tmp / f"gym-uv-cache-{os.getuid()}"
    if planted == "symlink":
        cache.symlink_to(elsewhere, target_is_directory=True)
    else:
        cache.mkdir()
        cache.chmod(0o775)

    stdout, _, _ = _run_private_uv_entrypoint(tmp_path, shared_uv="working", tmpdir=shared_tmp)

    fields = dict(part.split("=", 1) for part in stdout.split())
    assert fields["CACHE"] == f"{fields['SRC']}/uv-cache"
    assert not any(elsewhere.iterdir())


def test_a_private_uv_entrypoint_creates_its_shared_cache_dir_private(tmp_path: Path) -> None:
    shared_tmp = tmp_path / "shared-tmp"
    shared_tmp.mkdir()

    stdout, _, _ = _run_private_uv_entrypoint(tmp_path, shared_uv="working", tmpdir=shared_tmp)

    cache = shared_tmp / f"gym-uv-cache-{os.getuid()}"
    assert dict(part.split("=", 1) for part in stdout.split())["CACHE"] == str(cache)
    assert cache.stat().st_mode & 0o777 == 0o700


# ---------------------------------------------------------------------------
# planned_log_sources
# ---------------------------------------------------------------------------


def _ray_alongside_a_policy(tmp_path):
    return _placement_config(
        tmp_path,
        {
            "policy": _vllm(8000, "gpu", tensor_parallel_size=4),
            "ray": {"type": "ray", "container": "img", "node_pools": ["gpu", "aux"], "port": 6380},
        },
        _TWO_POOLS,
    )


def _with_a_collector(tmp_path):
    return SubmitConfig.model_validate(
        {
            "services": {"policy": _vllm(8000, "aux", tensor_parallel_size=4)},
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
            "driver": {"container": "gym:latest", "policy_model": "policy", "benchmarks": {"b": {"run": {}}}},
            "job": {"output_path": str(tmp_path / "jobs")},
            "otel": _TRACED_OTEL,
        }
    )


_LOG_PLAN_CONFIGS = {
    "two pinned services": lambda tmp_path: _placement_config(
        tmp_path,
        {
            "policy": _vllm(8000, "gpu", tensor_parallel_size=4),
            "scorer": _vllm(8001, "aux", tensor_parallel_size=4),
        },
        _TWO_POOLS,
    ),
    "a ray service with worker steps": _ray_alongside_a_policy,
    "a prefill/decode pair": lambda tmp_path: _pd_config(tmp_path),
    "a per-node prefill/decode pair": lambda tmp_path: _pd_config(tmp_path, services=_per_node_services()),
    "a telemetry collector": _with_a_collector,
}


@pytest.mark.parametrize("make_config", _LOG_PLAN_CONFIGS.values(), ids=_LOG_PLAN_CONFIGS.keys())
def test_the_planned_log_sources_are_exactly_the_logs_the_script_writes(tmp_path, make_config):
    config = make_config(tmp_path)
    compute = config.compute["hsg"]

    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], compute, tmp_path / "jobs" / "b")

    written = set(re.findall(r"--output=(logs/\S+)", script))
    planned = {source.location.replace("{job_id}", "$SLURM_JOB_ID") for source in planned_log_sources(config, compute)}
    assert written == planned
    assert len(written) > 1


def _without_telemetry(config):
    return config.model_copy(update={"otel": config.otel.model_copy(update={"enabled": False})})


def test_a_ray_service_plans_a_log_for_its_head_and_for_each_worker_step(tmp_path):
    config = _without_telemetry(_ray_alongside_a_policy(tmp_path))

    sources = planned_log_sources(config, config.compute["hsg"])

    assert [source.name for source in sources] == ["driver", "policy", "ray", "ray_aux_workers"]


def test_the_driver_is_planned_first_and_is_the_only_driver_source(tmp_path):
    config = _pd_config(tmp_path)

    sources = planned_log_sources(config, config.compute["hsg"])

    assert sources[0].name == "driver"
    assert [source.kind for source in sources].count("driver") == 1
    assert {source.kind for source in sources[1:]} == {"service"}


def test_a_prefill_decode_pair_plans_both_tiers_and_the_router(tmp_path):
    config = _without_telemetry(_pd_config(tmp_path))

    names = [source.name for source in planned_log_sources(config, config.compute["hsg"])]

    assert names == ["driver", "policy-prefill", "policy-decode", "policy"]


def test_the_telemetry_collector_has_a_planned_log_only_when_it_is_on(tmp_path):
    with_collector = _with_a_collector(tmp_path)
    without = _without_telemetry(with_collector)

    on = [s.name for s in planned_log_sources(with_collector, with_collector.compute["hsg"])]
    off = [s.name for s in planned_log_sources(without, without.compute["hsg"])]

    assert on == ["driver", COLLECTOR_SERVICE_NAME, "policy"]
    assert off == ["driver", "policy"]


def test_planned_locations_keep_the_job_id_open_for_the_reader(tmp_path):
    config = _pd_config(tmp_path)

    locations = [s.location for s in planned_log_sources(config, config.compute["hsg"])]

    assert locations[0] == "logs/driver-{job_id}.log"
    assert all("{job_id}" in location and "$SLURM_JOB_ID" not in location for location in locations)


def _target_config(tmp_path, **benchmark):
    return SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"hsg": {"type": "slurm", "account": "acct"}},
            "driver": {
                "container": "efb:latest",
                "benchmarks": {
                    "bmb": {
                        "prepare": {"config_paths": ["extra.yaml"]},
                        "run": {"num_samples_in_parallel": 8},
                        **benchmark,
                    }
                },
            },
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )


def _render_target(tmp_path, **benchmark):
    config = _target_config(tmp_path, **benchmark)
    return build_sbatch_script(
        config, "bmb", config.driver.benchmarks["bmb"], config.compute["hsg"], tmp_path / "jobs" / "x" / "bmb"
    )


def _gym_cmd(script: str) -> list[str]:
    return script[script.index("GYM_CMD=(") :].split("\n)", 1)[0].split()


def test_a_task_target_leads_the_run_and_prepare_runs_as_configured(tmp_path):
    """The target, harness and sandbox go to `gym eval run` only. `prepare` keeps its own settings, so a dataset
    adapter it names still writes the task folders the target reads."""
    script = _render_target(tmp_path, target="/data/bmb", agent="opencode_agent", sandbox="opensandbox")
    root = tmp_path / "jobs" / "x" / "bmb" / "artifacts" / "harbor"

    prepare = next(line for line in script.splitlines() if "gym eval prepare" in line)
    assert "+config_paths=[extra.yaml]" in prepare
    for target_word in ("/data/bmb", "--agent", "--sandbox", "harbor_output_root"):
        assert target_word not in prepare
    run = _gym_cmd(script)
    assert run[:9] == [
        "GYM_CMD=(",
        "gym",
        "eval",
        "run",
        "/data/bmb",
        "--agent",
        "opencode_agent",
        "--sandbox",
        "opensandbox",
    ]
    assert run[9] == f"+harbor_output_root={root}"
    assert run[10:12] == ["++absolute_ip_route_fallback=false", "++forward_configuration_refusals=false"]
    assert run[12].startswith("+output_jsonl_fpath=")
    assert "+num_samples_in_parallel=8" in run


def test_a_task_target_without_a_sandbox_names_only_the_agent(tmp_path):
    script = _render_target(tmp_path, target="harbor:org/set@1.0", agent="opencode_agent")

    assert _gym_cmd(script)[4:7] == ["harbor:org/set@1.0", "--agent", "opencode_agent"]
    assert "--sandbox" not in script


def test_a_task_target_with_an_empty_prepare_runs_no_separate_preparation(tmp_path):
    script = _render_target(
        tmp_path,
        target="/data/bmb",
        agent="opencode_agent",
        prepare={},
        run={"allow_unsupported_pairing": True},
    )

    assert "gym eval prepare" not in script
    run = _gym_cmd(script)
    assert run[:6] == ["GYM_CMD=(", "gym", "eval", "run", "/data/bmb", "--agent"]
    assert "+allow_unsupported_pairing=True" in run


def test_a_task_target_is_shell_quoted():
    from nemo_gym.orchestration.executors.utils import render_target_args

    assert render_target_args("/data/my tasks", agent="opencode_agent", sandbox=None, output_root="/jobs/a b") == [
        "'/data/my tasks'",
        "--agent",
        "opencode_agent",
        "'+harbor_output_root=/jobs/a b'",
        "++absolute_ip_route_fallback=false",
        "++forward_configuration_refusals=false",
    ]
    assert render_target_args(None, agent=None, sandbox=None, output_root="/jobs") == []


def test_a_submitted_task_run_keeps_the_laptop_run_settings_off():
    """`build_run` turns these on for `gym eval run <task folder>`; a submitted run overrides them on its command
    line, which Hydra merges after the run config, so it behaves as main's submitted runs."""
    from nemo_gym.config.global_config import (
        ABSOLUTE_IP_ROUTE_FALLBACK_KEY_NAME,
        FORWARD_CONFIGURATION_REFUSALS_KEY_NAME,
    )
    from nemo_gym.orchestration.executors.utils import render_target_args

    args = render_target_args("/data/t", agent="opencode_agent", sandbox="docker", output_root="/jobs")
    assert f"++{ABSOLUTE_IP_ROUTE_FALLBACK_KEY_NAME}=false" in args
    assert f"++{FORWARD_CONFIGURATION_REFUSALS_KEY_NAME}=false" in args


@pytest.mark.parametrize(
    ("value", "forwarded"),
    [
        (True, True),
        # A mapping renders no `+key=...` token, so the default stays and the setting stays off.
        ({}, False),
    ],
)
def test_a_laptop_run_setting_the_benchmarks_run_block_names_is_left_to_it(tmp_path, monkeypatch, value, forwarded):
    """A `run:` key renders as `+key=value`, which Hydra refuses after a `++key=false` for the same key: the job
    would exit before any rollout. The default is left out for it, and the command parses as `run_target` parses it."""
    from nemo_gym.data.tasks.harbor.build_options import _merged_cli_config
    from nemo_gym.orchestration.executors.utils import flatten_run_args, render_target_args

    monkeypatch.chdir(tmp_path)
    run = {"forward_configuration_refusals": value}
    tokens = render_target_args(
        "/data/t", agent="opencode_agent", sandbox=None, output_root="/jobs", run=run
    ) + flatten_run_args(run)
    # The run config build_run writes turns the setting on, so it is off only where the command line says so.
    assert ("++forward_configuration_refusals=false" in tokens) is not forwarded
    config = _merged_cli_config([shlex.split(token)[0] for token in tokens[3:]])
    assert bool(config.get("forward_configuration_refusals")) is forwarded
    assert config.absolute_ip_route_fallback is False


def test_a_submitted_slurm_run_leaves_a_laptop_setting_to_its_run_block(tmp_path):
    script = _render_target(
        tmp_path,
        target="/data/bmb",
        agent="opencode_agent",
        sandbox="opensandbox",
        run={"forward_configuration_refusals": True},
    )
    run = _gym_cmd(script)
    assert "+forward_configuration_refusals=True" in run
    assert "++forward_configuration_refusals=false" not in run
    assert "++absolute_ip_route_fallback=false" in run


@pytest.mark.parametrize(
    "root", ["/jobs/a/artifacts/harbor", "/jobs/a b/artifacts/harbor", "/jobs/(x) 'y'/harbor", "/jobs/a=b,c/harbor"]
)
def test_a_rendered_output_root_is_the_same_path_after_the_shell_and_hydra(root):
    from nemo_gym.data.tasks.harbor.prepare import output_root_from_overrides
    from nemo_gym.orchestration.executors.utils import render_target_args

    words = shlex.split(
        " ".join(render_target_args("/data/t", agent="opencode_agent", sandbox=None, output_root=root))
    )
    token = next(word for word in words if word.startswith("+harbor_output_root="))

    assert str(output_root_from_overrides([token])) == root


def test_a_benchmark_without_a_target_renders_no_target_arguments(tmp_path):
    script = _render_target(tmp_path)

    assert "--agent" not in script
    assert "harbor_output_root" not in script


@pytest.mark.parametrize(
    ("benchmark", "message"),
    [
        ({"agent": "opencode_agent"}, "without a `target`"),
        ({"sandbox": "opensandbox"}, "without a `target`"),
        ({"target": "/data/bmb"}, "without an `agent`"),
        (
            {"target": "/data/bmb", "agent": "opencode_agent", "command": "harness", "run": {}},
            "both `command` and `target`",
        ),
        ({"target": "", "agent": "opencode_agent"}, "at least 1 character"),
        ({"target": "/data/bmb", "agent": ""}, "at least 1 character"),
        ({"target": "/data/bmb", "agent": "opencode_agent", "run": {"exclude_tasks": "bad-*"}}, "`exclude_tasks`"),
        (
            {"target": "/data/bmb", "agent": "opencode_agent", "run": {"only_tasks": "a", "skip_unloadable": True}},
            "`only_tasks`, `skip_unloadable`",
        ),
    ],
)
def test_a_task_target_needs_an_agent_and_not_a_command(tmp_path, benchmark, message):
    with pytest.raises(ValueError, match=message):
        _target_config(tmp_path, **benchmark)


def test_a_benchmark_without_a_target_saves_the_config_it_always_did(tmp_path):
    saved = _target_config(tmp_path).driver.benchmarks["bmb"].model_dump()
    assert not {"target", "agent", "sandbox"} & set(saved)

    with_target = _target_config(tmp_path, target="/data/bmb", agent="opencode_agent").driver.benchmarks["bmb"]
    assert with_target.model_dump()["target"] == "/data/bmb"
    assert (
        SubmitConfig.model_validate(
            {
                "services": {},
                "compute": {"hsg": {"type": "slurm", "account": "acct"}},
                "driver": {"container": "efb:latest", "benchmarks": {"bmb": with_target.model_dump()}},
                "job": {"output_path": str(tmp_path / "jobs")},
            }
        )
        .driver.benchmarks["bmb"]
        .target
        == "/data/bmb"
    )


def test_a_referenced_pinned_service_host_reaches_the_driver_and_the_hydra_override(tmp_path):
    config = SubmitConfig.model_validate(
        {
            "services": {
                "policy": _vllm(8000, "gpu", tensor_parallel_size=4),
                "scorer": _vllm(8001, "aux", tensor_parallel_size=4),
            },
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
            "driver": {
                "container": "gym:latest",
                "benchmarks": {"b": {"run": {"judge_url": "service:scorer.url", "policy_model": {}}}},
            },
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(
        config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
    )
    assert "GYM_SERVICE_SCORER_HOST=${gym_nodes[1]} " in script
    assert "'+judge_url=http://${oc.env:GYM_SERVICE_SCORER_HOST}:8001/v1'" in script
    assert "GYM_SERVICE_POLICY_HOST=${gym_nodes[0]} " not in script  # not passed to the driver: no reference
    assert 'export GYM_SERVICE_POLICY_HOST="${gym_nodes[0]}"' in script  # but every component's host is exported


def test_a_runtime_api_key_of_a_declarative_service_is_exported_to_the_driver_from_the_job_environment(tmp_path):
    config = SubmitConfig.model_validate(
        {
            "services": {
                "policy": _vllm(8000, "gpu", tensor_parallel_size=4),
                "judge": {
                    "type": "openai_compatible",
                    "base_url": "https://judge.example.com/v1",
                    "model": "m",
                    "api_key": "runtime:JUDGE_API_KEY",
                },
            },
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
            "driver": {
                "container": "gym:latest",
                "benchmarks": {"b": {"run": {"judge_key": "service:judge.api_key", "policy_model": {}}}},
            },
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(
        config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
    )
    assert "JUDGE_API_KEY=${JUDGE_API_KEY}" in script
    assert "'+judge_key=${oc.env:JUDGE_API_KEY}'" in script


def test_each_benchmark_job_runs_its_driver_where_its_own_policy_runs(tmp_path):
    config = SubmitConfig.model_validate(
        {
            "services": {
                "a": _vllm(8000, "gpu", tensor_parallel_size=4, served_model_name="model-a"),
                "b": _vllm(8001, "aux", tensor_parallel_size=4, served_model_name="model-b"),
            },
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
            "driver": {
                "container": "gym:latest",
                "benchmarks": {"first": {"run": _policy_run("a")}, "second": {"run": _policy_run("b")}},
            },
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    nodelists = {}
    for name in ("first", "second"):
        script = build_sbatch_script(
            config, name, config.driver.benchmarks[name], config.compute["hsg"], tmp_path / name
        )
        driver = next(line for line in script.splitlines() if "--output=logs/driver-$SLURM_JOB_ID.log" in line)
        nodelists[name] = [n for n in (0, 1) if f'--nodelist="${{gym_nodes[{n}]}}" --nodes=1 --ntasks=1' in driver]
    assert nodelists == {"first": [0], "second": [1]}


def test_the_exports_section_names_every_node_and_component_after_the_node_list(tmp_path):
    config = _pd_config(tmp_path)
    script = build_sbatch_script(
        config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
    )
    node_list = script.index("gym_nodes=($(scontrol")
    exports = script.index("# Gym exports")
    assert node_list < exports < script.index("export GYM_POOL_")
    for var in (
        'GYM_NODE_0="${gym_nodes[0]}"',
        "GYM_SERVICE_POLICY_PREFILL_PORT=",
        "GYM_SERVICE_POLICY_DECODE_HOST=",
        "GYM_SERVICE_POLICY_HOST=",
    ):
        assert f"export {var}" in script


def test_two_services_whose_names_differ_only_in_punctuation_are_refused(tmp_path):
    with pytest.raises(ValueError, match="both map to the variable name JUDGE_A"):
        SubmitConfig.model_validate(
            {
                "services": {"judge-a": _vllm(8000, "gpu", tensor_parallel_size=4), "judge_a": _vllm(8001, "aux")},
                "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
                "driver": {"container": "g", "benchmarks": {"b": {"run": {"policy_model": {}}}}},
                "job": {"output_path": str(tmp_path / "jobs")},
            }
        )


def test_a_router_that_starts_after_its_components_waits_for_each_tier_first(tmp_path):
    services = _pd_services()
    services["policy"]["health_check"] = {"start": "after_components"}
    config = _pd_config(tmp_path, services=services)
    script = build_sbatch_script(
        config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
    )
    router_step = script.index("# service: policy\n")
    assert script.index("Wait for policy-prefill") < script.index("Wait for policy-decode") < router_step
    assert "vllm-router" in _step(script, "policy")
    assert "POLICY_PREFILL_PID=" in script[: script.index("Wait for policy-prefill")]
    default = build_sbatch_script(
        _pd_config(tmp_path), "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "jobs" / "b"
    )
    assert default.index("Wait for policy-prefill") > default.index("POLICY_PID=")


def test_a_service_named_like_a_component_path_is_refused(tmp_path):
    services = _pd_services()
    services["policy/prefill"] = _vllm(8100, "gpu", tensor_parallel_size=4)
    with pytest.raises(ValueError, match="claimed twice"):
        _pd_config(tmp_path, services=services)


def test_start_after_components_on_a_tier_is_refused(tmp_path):
    services = _pd_services()
    services["policy"]["prefill"]["health_check"] = {"start": "after_components"}
    with pytest.raises(ValueError, match="policy/prefill.*has no components"):
        _pd_config(tmp_path, services=services)


def test_start_after_components_on_a_service_without_components_is_refused(tmp_path):
    with pytest.raises(ValueError, match="has no components"):
        SubmitConfig.model_validate(
            {
                "services": {
                    "s": {**_vllm(8000, "gpu", tensor_parallel_size=4), "health_check": {"start": "after_components"}}
                },
                "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_POOLS}},
                "driver": {"container": "g", "benchmarks": {"b": {"run": {"policy_model": {}}}}},
                "job": {"output_path": str(tmp_path / "jobs")},
            }
        )


_ONE_EIGHT_GPU_NODE = {"gpu": {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 8}}
_TWO_EIGHT_GPU_NODES = {"gpu": {"partition": "batch", "nodes": 2, "ntasks_per_node": 1, "gpus_per_node": 8}}
_THREE_EIGHT_GPU_NODES = {"gpu": {"partition": "batch", "nodes": 3, "ntasks_per_node": 1, "gpus_per_node": 8}}


def test_a_single_node_prefill_decode_pair_without_pools_declares_the_node_array_its_router_reads(tmp_path):
    services = {
        "policy": {
            "type": "vllm_pd",
            "container": "img",
            "model": "/ckpt",
            "prefill": {"tensor_parallel_size": 2},
            "decode": {"tensor_parallel_size": 2},
        }
    }
    config = SubmitConfig.model_validate(
        {
            "services": services,
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _ONE_EIGHT_GPU_NODE}},
            "driver": {"container": "img", "benchmarks": {"b": {"run": _policy_run()}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "b")
    assert script.index("gym_nodes=(") < script.index("vllm-router")
    assert '--prefill "http://${gym_nodes[0]}:8001"' in _step(script, "policy")


def test_the_driver_receives_the_planned_host_of_a_pinned_service_that_is_not_the_first_of_its_pool(tmp_path):
    # TP8 policy fills node 0 of the pool; the TP4 judge pinned to the same pool is packed onto node 1.
    config = SubmitConfig.model_validate(
        {
            "services": {
                "policy": _vllm(8000, "gpu", tensor_parallel_size=8),
                "judge": _vllm(8100, "gpu", tensor_parallel_size=4),
            },
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _TWO_EIGHT_GPU_NODES}},
            "driver": {
                "container": "img",
                "benchmarks": {"b": {"run": {**_policy_run(), "judge_url": "service:judge.url"}}},
            },
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "b")
    driver = next(line for line in script.splitlines() if "--output=logs/driver-$SLURM_JOB_ID.log" in line)
    assert "GYM_SERVICE_JUDGE_HOST=${gym_nodes[1]}" in driver


def test_a_ray_service_whose_head_is_not_the_first_node_of_its_pool_gets_every_other_node_as_worker(tmp_path):
    # The TP8 policy takes node 0; the TP4 policy-bound model lands on node 1, where the Ray head runs.
    config = SubmitConfig.model_validate(
        {
            "services": {
                "big": _vllm(8001, "gpu", tensor_parallel_size=8),
                "policy": _vllm(8000, "gpu", tensor_parallel_size=4),
                "ray": {"type": "ray", "container": "img", "node_pools": ["gpu"]},
            },
            "compute": {"hsg": {"type": "slurm", "account": "acct", "node_pools": _THREE_EIGHT_GPU_NODES}},
            "driver": {"container": "img", "benchmarks": {"b": {"run": _policy_run()}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["hsg"], tmp_path / "b")
    workers = next(line for line in script.splitlines() if line.startswith("export GYM_RAY_RAY_GPU_WORKERS="))
    assert workers == 'export GYM_RAY_RAY_GPU_WORKERS="${gym_nodes[0]},${gym_nodes[2]}"'
    assert "--nodes=2 --ntasks=2" in _step(script, "ray_gpu_workers")
