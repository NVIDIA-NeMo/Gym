# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise serving and an attached evaluation step with local Slurm stand-ins."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo_gym.metrics.inference_metrics import InferenceMetricsConfig
from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.executors.slurm import script as renderer


ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "benchmarks/nemotron_3.5_super/sbatch_external_vllm.sh"


def run_bash(script: str, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        ["bash", "-c", script],
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=10)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


@pytest.mark.parametrize("eval_status,server_status", [(0, None), (17, None), (None, 23)])
def test_serving_and_evaluation_share_job_and_stop_each_other(tmp_path: Path, monkeypatch, eval_status, server_status):
    (tmp_path / "logs").mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    config = SubmitConfig.model_validate(
        {
            "services": {},
            "otel": {"enabled": False},
            "compute": {
                "cluster": {
                    "type": "slurm",
                    "account": "unused",
                    "allocation_launcher": ["launch", "{job_script}"],
                    "node_pools": {"cpu": {"partition": "cpu"}},
                }
            },
            "driver": {
                "container": "evaluation.sqsh",
                "env": {
                    "GYM_SERVING_BASE_URL": "runtime:GYM_SERVING_BASE_URL",
                    "GYM_SERVING_INFERENCE_METRICS": "runtime:GYM_SERVING_INFERENCE_METRICS",
                },
                "benchmarks": {"tasks": {"run": {"policy_base_url": "http://unused"}}},
            },
            "job": {"output_path": str(tmp_path)},
        }
    )
    monkeypatch.setattr(renderer, "render_driver_entrypoint", lambda **kwargs: "dummy-evaluation")
    job_script = tmp_path / "job.sh"
    job_script.write_text(
        renderer.build_sbatch_script(
            config,
            "tasks",
            config.driver.benchmarks["tasks"],
            config.compute["cluster"],
            tmp_path,
        )
    )
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(
        f"#!{sys.executable}\nimport os,json\nfrom pathlib import Path\n"
        'if "batch_command" in os.environ:\n'
        f"    Path({str(tmp_path / 'submitted.json')!r}).write_text(json.dumps(dict(os.environ)))\n"
        'print("12345")\n'
    )
    sbatch.chmod(0o755)
    srun = bin_dir / "srun"
    srun.write_text(
        f"#!{sys.executable}\n"
        + """import json,os,signal,sys,time
from pathlib import Path
root=Path(os.environ["TEST_ROOT"])
is_eval="--container-image=evaluation.sqsh" in sys.argv
role="evaluation" if is_eval else "serving"
(root/(role+".json")).write_text(json.dumps({"args":sys.argv[1:],"job":os.environ["SLURM_JOB_ID"],"router":os.environ.get("GYM_SERVING_BASE_URL"),"metrics":os.environ.get("GYM_SERVING_INFERENCE_METRICS")}))
def stop(signum,frame):
    (root/(role+".stopped")).touch()
    sys.exit(143)
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
key="TEST_EVAL_STATUS" if is_eval else "TEST_SERVER_STATUS"
if os.environ.get(key):
    while not (root/(("serving" if is_eval else "evaluation")+".json")).exists():
        time.sleep(0.01)
    time.sleep(0.1)
    sys.exit(int(os.environ[key]))
while True:
    time.sleep(0.01)
"""
    )
    srun.chmod(0o755)
    for command, body in {
        "scontrol": "printf 'inference-1\\ninference-2\\n'",
        "getent": "echo '10.0.0.1 inference-1'",
    }.items():
        stub = bin_dir / command
        stub.write_text("#!/bin/bash\n" + body + "\n")
        stub.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "USER": "test",
        "MODEL": "/model",
        "MODEL_NAME": "model",
        "CONTAINER": "serving.sqsh",
        "MOUNTS": "/tmp:/tmp",
        "VLLM_CONFIG": "/unused/config.sh",
        "NUM_PREFILL_NODES": "1",
        "NUM_DECODE_NODES": "1",
        "VLLM_PREFILL_ENGINES_PER_NODE": "4",
        "ENABLE_MOONCAKE": "1",
        "ENABLE_MOONCAKE_DISK_OFFLOAD": "1",
        "MOONCAKE_SSD_PATH": "/ssd",
        "EXPERIMENT_NAME": "test",
        "GYM_PYTHON": sys.executable,
        "EVAL_JOB_SCRIPT": str(job_script),
        "TEST_ROOT": str(tmp_path),
        "TEST_EVAL_STATUS": "" if eval_status is None else str(eval_status),
        "TEST_SERVER_STATUS": "" if server_status is None else str(server_status),
    }
    submitted = subprocess.run(
        ["bash", str(LAUNCHER)], env=env, cwd=tmp_path, text=True, capture_output=True, timeout=10
    )
    assert submitted.returncode == 0, submitted.stderr
    job_env = json.loads((tmp_path / "submitted.json").read_text())
    result = run_bash(
        job_env["batch_command"],
        {
            **job_env,
            "SLURM_JOB_ID": "12345",
            "SLURM_JOB_ACCOUNT": "gpu-account",
            "SLURM_JOB_NODELIST": "inference-[1-2]",
            "SLURM_SUBMIT_DIR": str(tmp_path),
        },
        tmp_path,
    )
    assert result.returncode == (server_status if server_status is not None else eval_status), result.stderr
    serving = json.loads((tmp_path / "serving.json").read_text())
    evaluation = json.loads((tmp_path / "evaluation.json").read_text())
    assert serving["job"] == evaluation["job"] == "12345"
    assert evaluation["router"] == "http://10.0.0.1:8000/v1"
    monkeypatch.setenv("GYM_SERVING_INFERENCE_METRICS", evaluation["metrics"])
    decoded = OmegaConf.create({"inference_metrics": "${oc.create:${oc.env:GYM_SERVING_INFERENCE_METRICS}}"})
    metrics = InferenceMetricsConfig.model_validate(OmegaConf.to_container(decoded, resolve=True)["inference_metrics"])
    assert metrics.enabled
    assert {name: str(url) for name, url in metrics.endpoints.items()} == {
        **{f"node{i}": f"http://inference-1:{8001 + i}/metrics" for i in range(4)},
        "node4": "http://inference-2:8001/metrics",
    }
    assert str(metrics.router_endpoints["main"]) == "http://inference-1:29000/metrics"
    assert str(metrics.mooncake_endpoint) == "http://inference-1:9003/metrics"
    assert {name: str(url) for name, url in metrics.mooncake_client_endpoints.items()} == {
        "ssd0": "http://inference-1:9300/metrics",
        "ssd1": "http://inference-2:9300/metrics",
    }
    assert "--nodelist=inference-2" in evaluation["args"]
    assert "--gpus=0" in evaluation["args"]
    assert (tmp_path / ("evaluation.stopped" if server_status else "serving.stopped")).exists()
