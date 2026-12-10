# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run rendered evaluation steps in an allocation supplied by a serving launcher."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.executors.slurm import script as slurm_script
from nemo_gym.orchestration.executors.slurm.scheduler import _parse_sbatch_results, _sbatch_command


def config_document(tmp_path: Path) -> dict:
    return {
        "services": {},
        "otel": {"enabled": False},
        "compute": {
            "cluster": {
                "type": "slurm",
                "account": "unused-eval-account",
                "allocation_launcher": ["launch-serving", "{job_script}"],
                "node_pools": {"cpu": {"partition": "cpu", "nodes": 1, "extra_args": {"cpus-per-task": "8"}}},
            }
        },
        "driver": {
            "container": "evaluation.sqsh",
            "gym_install": {"repo": "https://example.org/Gym.git", "ref": "a" * 40},
            "env": {"GYM_SERVING_BASE_URL": "runtime:GYM_SERVING_BASE_URL"},
            "benchmarks": {
                "tasks": {
                    "prepare": {"config_paths": ["tasks.yaml"]},
                    "run": {
                        "policy_base_url": r"${oc.env:GYM_SERVING_BASE_URL}",
                        "num_repeats": 3,
                    },
                }
            },
        },
        "job": {"output_path": str(tmp_path)},
    }


@pytest.mark.parametrize("exit_code", [0, 7])
def test_allocation_launcher_preserves_argv_and_submission_status(tmp_path: Path, exit_code: int):
    job_script = tmp_path / 'job $(touch BAD) "quote".sh'
    capture = tmp_path / "argv.json"
    launcher = [
        sys.executable,
        "-c",
        (
            "import json,sys; from pathlib import Path; "
            f"Path({str(capture)!r}).write_text(json.dumps(sys.argv[1:])); "
            f"print('12345' if {exit_code} == 0 else 'launcher failed'); sys.exit({exit_code})"
        ),
        "{job_script}",
    ]
    command = _sbatch_command("tasks", job_script, allocation_launcher=launcher)
    result = subprocess.run(["bash", "-c", command], text=True, capture_output=True, check=True, cwd=tmp_path)
    assert json.loads(capture.read_text()) == [str(job_script)]
    assert not (tmp_path / "BAD").exists()
    job_id, error = _parse_sbatch_results(result.stdout)["tasks"]
    assert (job_id, error) == (("12345", None) if exit_code == 0 else (None, "launcher failed"))


@pytest.mark.parametrize("status", [0, 19])
def test_rendered_driver_uses_one_cpu_step_and_runtime_router(tmp_path: Path, monkeypatch, status: int):
    config = SubmitConfig.model_validate(config_document(tmp_path))
    captured = tmp_path / "srun.json"
    stub = tmp_path / "srun"
    stub.write_text(
        f"#!{sys.executable}\nimport os,json,sys\nfrom pathlib import Path\n"
        f'Path({str(captured)!r}).write_text(json.dumps({{"argv":sys.argv[1:],"url":os.environ["GYM_SERVING_BASE_URL"]}}))\n'
        f"sys.exit({status})\n"
    )
    stub.chmod(0o755)
    entrypoints = []

    def entrypoint(**kwargs):
        entrypoints.append(kwargs)
        return "dummy-evaluation"

    monkeypatch.setattr(slurm_script, "render_driver_entrypoint", entrypoint)
    compute = config.compute["cluster"]
    script = slurm_script.build_sbatch_script(config, "tasks", config.driver.benchmarks["tasks"], compute, tmp_path)
    result = subprocess.run(
        ["bash", "-s"],
        input=script,
        text=True,
        capture_output=True,
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GYM_EVAL_NODE": "inference-2",
            "GYM_SERVING_BASE_URL": "http://router:8000/v1",
            "SLURM_JOB_ID": "987",
            "SLURM_JOB_ACCOUNT": "serving-account",
        },
    )
    assert result.returncode == status, result.stderr
    called = json.loads(captured.read_text())
    for argument in (
        "--overlap",
        "--exact",
        "--nodes=1",
        "--ntasks=1",
        "--gpus=0",
        "--cpus-per-task=8",
        "--nodelist=inference-2",
        "--account=serving-account",
        "--container-image=evaluation.sqsh",
    ):
        assert argument in called["argv"]
    assert called["url"] == "http://router:8000/v1"
    assert entrypoints[0]["ref"] == "a" * 40
    assert shlex.split(entrypoints[0]["prepare_cmd"]) == ["gym", "eval", "prepare", "+config_paths=[tasks.yaml]"]
    assert "sbatch " not in script


@pytest.mark.parametrize("kind", ["resume", "services", "gpus"])
def test_shared_allocation_refuses_unsupported_scheduling(tmp_path: Path, kind: str):
    document = config_document(tmp_path)
    if kind == "resume":
        document["driver"]["benchmarks"]["tasks"]["resumable"] = True
    elif kind == "services":
        document["services"]["judge"] = {"type": "vllm", "model": "judge", "container": "judge.sqsh"}
    else:
        document["compute"]["cluster"]["node_pools"]["cpu"]["gpus_per_node"] = 1
    with pytest.raises(ValueError, match="allocation_launcher"):
        SubmitConfig.model_validate(document)


def test_collector_port_offset_keeps_shared_drivers_isolated(tmp_path: Path):
    import yaml

    from nemo_gym.orchestration.api import OtelConfig
    from nemo_gym.orchestration.executors.otel import render_collector_config

    assert "port_offset" not in OtelConfig().model_dump()
    ports = []
    for offset in (10000, 10010):
        document = config_document(tmp_path)
        document["otel"] = {"enabled": True, "remote_export": False, "port_offset": offset}
        config = SubmitConfig.model_validate(document)
        collector = yaml.safe_load(render_collector_config(config, "tasks", tmp_path))
        protocols = collector["receivers"]["otlp"]["protocols"]
        endpoints = {
            protocols["grpc"]["endpoint"],
            protocols["http"]["endpoint"],
            collector["extensions"]["health_check"]["endpoint"],
        }
        assert len(endpoints) == 3
        ports.append(endpoints)
        assert collector["service"]["telemetry"]["metrics"]["level"] == "none"
        compute = config.compute["cluster"]
        script = slurm_script.build_sbatch_script(
            config, "tasks", config.driver.benchmarks["tasks"], compute, tmp_path
        )
        assert f"OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:{4318 + offset}" in script
        assert f":{4319 + offset}/" in script
        assert config.otel.model_dump()["port_offset"] == offset
        shutdown = slurm_script._render_collector_shutdown(config, tmp_path, driver_node=0)
        assert '--nodelist="${gym_nodes[0]}"' in shutdown
        assert "--gpus=0" in shutdown
    assert not ports[0] & ports[1]


@pytest.mark.parametrize("port_offset", [0, 10000])
def test_shared_collector_health_probe_reaches_evaluation_node(tmp_path: Path, port_offset: int) -> None:
    document = config_document(tmp_path)
    document["otel"] = {
        "enabled": True,
        "remote_export": False,
        "port_offset": port_offset,
        "health_check_timeout_seconds": 5,
    }
    config = SubmitConfig.model_validate(document)
    probe = tmp_path / "probe.txt"
    driver = tmp_path / "driver.json"
    expected_url = f"http://inference-2:{4319 + port_offset}/"
    # Only the collector's actual host answers; a localhost probe must prevent driver startup.
    curl = tmp_path / "curl"
    curl.write_text(
        f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
        f"Path({str(probe)!r}).write_text(sys.argv[-1])\n"
        f"sys.exit(0 if sys.argv[-1] == {expected_url!r} else 7)\n"
    )
    srun = tmp_path / "srun"
    srun.write_text(
        f"#!{sys.executable}\nimport json,sys\nfrom pathlib import Path\n"
        "if any(arg.startswith('--output=logs/driver-') for arg in sys.argv[1:]):\n"
        f"    Path({str(driver)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    sleep = tmp_path / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    for stub in (curl, srun, sleep):
        stub.chmod(0o755)
    script = slurm_script.build_sbatch_script(
        config, "tasks", config.driver.benchmarks["tasks"], config.compute["cluster"], tmp_path
    )
    result = subprocess.run(
        ["bash", "-s"],
        input=script,
        text=True,
        capture_output=True,
        timeout=10,
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "USER": "test-user",
            "SLURM_JOB_ID": "987",
            "SLURM_JOB_ACCOUNT": "serving-account",
            "SLURM_JOB_NODELIST": "inference-[1-2]",
            "GYM_EVAL_NODE": "inference-2",
            "GYM_SERVING_BASE_URL": "http://inference-1:8000/v1",
        },
    )
    assert probe.read_text() == expected_url
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--nodelist=inference-2" in json.loads(driver.read_text())
