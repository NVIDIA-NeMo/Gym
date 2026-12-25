# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


SCRIPT = Path(__file__).resolve().parents[3] / "benchmarks/nemotron_3.5_super/sbatch_external_vllm.sh"
BASH = shutil.which("bash")


@unittest.skipUnless(BASH, "Launcher tests require Bash")
class TestSuperVllmLauncher(unittest.TestCase):
    def setUp(self) -> None:
        workdir = TemporaryDirectory(prefix="gym-launcher-")
        self.addCleanup(workdir.cleanup)
        self.workdir = workdir.name
        # Never inherit cluster credentials, tuning overrides, or real sbatch commands.
        self.env = {
            "PATH": os.defpath,
            # Bypass the sleep() stubs even in background functions on macOS Bash.
            "TEST_SLEEP": shutil.which("sleep", path=os.defpath),
            "USER": "launcher-test",
            "MODEL": "/test/model",
            "CONTAINER": "/test/image.sqsh",
            "MOUNTS": "/test:/test",
            "VLLM_CONFIG": "/dev/null",
            "EXPERIMENT_NAME": "launcher-test",
            "NUM_PREFILL_NODES": "4",
            "NUM_DECODE_NODES": "4",
            "SLURM_PROCID": "0",
            "SLURM_JOB_ID": "12345",
            "SLURM_JOB_USER": "launcher-test",
            "ROUTER_NODE": "node0",
            "ALL_NODES": "node0 node1 node2 node3 node4 node5 node6 node7",
        }

    def run_shell(self, command: str, *args: str, env: dict[str, str] | None = None) -> tuple[int, str, str]:
        proc = subprocess.Popen(
            [BASH, "--noprofile", "--norc", "-c", command, "launcher-test", *args],
            env=self.env | (env or {}),
            cwd=self.workdir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # The failure-path tests must terminate instead of leaking a polling worker.
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
            self.fail(f"Launcher did not terminate. stdout={stdout!r}, stderr={stderr!r}")
        return proc.returncode, stdout, stderr

    def require_batch_bash(self) -> None:
        # The batch script uses [[ -v ]] and wait -n -p; macOS ships Bash 3.2.
        status, _, _ = self.run_shell("(( BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1) ))")
        if status:
            self.skipTest("Generated batch scripts require Bash 5.1 or newer")

    def capture_submission(self, *eval_args, env=None):
        # Capture generated commands and both sbatch calls without submitting jobs.
        stub = r"""
sbatch() {
    if [[ -n "${vllm_command:-}" ]]; then
        printf '%s\0' "$eval_command" "$vllm_command" "$batch_command" >&2
    fi
    printf '%s\0' "$@" >&2
    printf '\0' >&2
    printf '12345\n'
}
launcher_script=$1
shift
source "$launcher_script" "$@"
"""
        status, _, captured = self.run_shell(stub, str(SCRIPT), *eval_args, env=env)
        self.assertEqual(status, 0, captured)
        eval_command, pd_command, batch_command, submissions = captured.split("\0", 3)
        self.assertTrue(submissions.endswith("\0\0"))
        calls = [call.split("\0") for call in submissions.removesuffix("\0\0").split("\0\0")]
        return eval_command, pd_command, batch_command, calls

    def generate_commands(self, *overrides, env=None):
        eval_command, pd_command, _, _ = self.capture_submission("--config", "benchmark.yaml", *overrides, env=env)
        return eval_command, pd_command

    def eval_arguments(self, *overrides: str, env: dict[str, str] | None = None, stage: str = "run") -> list[str]:
        command, _ = self.generate_commands(*overrides, env=env)
        command = command.replace("source /opt/Gym_venv/bin/activate", ":").replace("cd /opt/Gym\n", ":\n")
        stubs = r"""
# Supply model parameters for the default /dev/null fixture; real configs replace these.
GYM_MODEL_PARAMS=(++policy_model.responses_api_models.vllm_model.sampling_overrides.temperature=1.0)
gym() {
    if [[ "$2" == "$TEST_GYM_STAGE" ]]; then printf '%s\0' "$@"; fi
}
date() { printf '%s\n' "${TEST_DATE:-20260909_120000}"; }
getent() { printf '10.0.0.1 node0\n'; }
"""
        status, stdout, stderr = self.run_shell(stubs + command, env=(env or {}) | {"TEST_GYM_STAGE": stage})
        self.assertEqual(status, 0, stderr)
        return stdout.rstrip("\0").split("\0")

    def test_container_image_is_imported_for_each_job_attempt(self) -> None:
        for warmup in (False, True):
            env = {"SAVE_WARMED_CONTAINER": f"{self.workdir}/new.sqsh"} if warmup else {}
            _, _, batch, _ = self.capture_submission(env=env)
            launch = batch.split("server_step=$!", 1)[0]
            names = []
            for job, restart in (("12345", "0"), ("12346", "0"), ("12346", "1")):
                with self.subTest(warmup=warmup, job=job, restart=restart):
                    status, _, stderr = self.run_shell(
                        "scontrol() { printf 'node0\\n'; }\n"
                        "srun() { printf '%s\\0' \"$@\" >&2; }\n" + launch + "\nwait\n",
                        env={
                            "SLURM_JOB_ID": job,
                            "SLURM_RESTART_COUNT": restart,
                            "SLURM_JOB_NODELIST": "node0",
                            "SLURM_SUBMIT_DIR": self.workdir,
                            "vllm_command": "true",
                        },
                    )
                    self.assertEqual(status, 0, stderr)
                    args = stderr.rstrip("\0").split("\0")
                    self.assertIn("--container-image=/test/image.sqsh", args)
                    container_env = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--container-env="))
                    self.assertEqual(
                        set(container_env.split(",")),
                        {
                            "UCX_TLS",
                            "UCX_NET_DEVICES",
                            "UCX_RNDV_SCHEME",
                            "UCX_RNDV_THRESH",
                            "NCCL_CUMEM_ENABLE",
                            "NCCL_MNNVL_ENABLE",
                            "NCCL_NVLS_ENABLE",
                            "MOONCAKE_DEVICE_NAMES",
                            "MC_TE_FILTERS",
                            "WITH_NVIDIA_PEERMEM",
                        },
                    )
                    mounts = next(
                        arg.removeprefix("--container-mounts=")
                        for arg in args
                        if arg.startswith("--container-mounts=")
                    )
                    self.assertEqual(mounts, "/test:/test")
                    name = next(arg for arg in args if arg.startswith("--container-name="))
                    self.assertEqual(name, f"--container-name=vllm-{'warm-' if warmup else ''}{job}-{restart}")
                    names.append(name)
            self.assertEqual(len(set(names)), 3)

    def test_warmup_collects_from_stopped_containers_using_shared_files(self) -> None:
        stubs = r"""
set -euo pipefail
nodes=(node0 node1 node2 node3 node4 node5 node6 node7)
worker_container=test
cache_export_dir=$(mktemp -d "$PWD/.vllm-warm.XXXXXX")
"$TEST_SLEEP" 30 >/dev/null 2>&1 &
server_step=$!
serving_pid=$server_step
server_reaped=0
trap 'kill "$serving_pid" 2>/dev/null || true; builtin wait "$serving_pid" 2>/dev/null || true' EXIT
wait() {
    local status=0
    builtin wait "$@" || status=$?
    server_reaped=1
    return "$status"
}
srun() {
    if (( ! server_reaped )) || kill -0 "$serving_pid" 2>/dev/null || [[ -n "$server_step" ]]; then
        echo "Cache collection started before serving stopped and was reaped" >&2
        return 99
    fi
    printf '%s\0' "$@" >&2
    printf '\0' >&2
    printf 'launcher diagnostic\n'
    for arg in "$@"; do
        if [[ "$arg" == "--nodelist=$FAIL_NODE" ]]; then
            return 23
        fi
    done
}
"""
        for mode, allow_empty_autotune in product(("independent", "coupled"), ("0", "1")):
            for fail_node in ("", "node3"):
                with self.subTest(mode=mode, fail_node=fail_node, allow_empty_autotune=allow_empty_autotune):
                    _, _, batch, _ = self.capture_submission(
                        env={
                            "SAVE_WARMED_CONTAINER": f"{self.workdir}/new.sqsh",
                            "VLLM_PD_DEPLOYMENT_MODE": mode,
                            "WARMUP_ALLOW_EMPTY_AUTOTUNE": allow_empty_autotune,
                        }
                    )
                    start = "    # Stop and reap the serving step before collecting caches."
                    transfer = (
                        start + batch.split(start, 1)[1].split('    test -s "$cache_export_dir/warmed.sqsh"', 1)[0]
                    )
                    status, stdout, stderr = self.run_shell(
                        stubs + transfer,
                        env={"warm_cache_helper": "helper code", "FAIL_NODE": fail_node},
                    )
                    self.assertEqual(status, 23 if fail_node else 0, stderr)
                    calls = [call.split("\0") for call in stderr.removesuffix("\0\0").split("\0\0")]
                    self.assertEqual(len(calls), 4 if fail_node else 9)
                    self.assertEqual(stdout.count("launcher diagnostic"), len(calls))
                    for node, args in enumerate(calls):
                        operation, option = ("dump", "--output") if node < 8 else ("install", "--input")
                        path = args[args.index(option) + 1]
                        self.assertIn(f"--nodelist=node{node if node < 8 else 0}", args)
                        self.assertIn("--container-name=test:no_exec", args)
                        self.assertFalse(any(arg.startswith("--container-image=") for arg in args))
                        self.assertIn(f"--container-mounts={Path(path).parent}:{Path(path).parent}", args)
                        self.assertTrue(Path(path).parent.is_dir())
                        self.assertEqual(Path(path).name, "caches.tar")
                        self.assertIn(operation, args)
                        self.assertEqual("--allow-empty-autotune" in args, allow_empty_autotune == "1")
                        self.assertEqual("--allow-empty" in args, mode == "coupled" and node in (1, 2, 3, 5, 6, 7))

    def test_export_is_verified_in_fresh_container_before_publication(self) -> None:
        destination = Path(self.workdir) / "published.sqsh"
        _, _, batch, _ = self.capture_submission(env={"SAVE_WARMED_CONTAINER": str(destination)})
        start = '    test -s "$cache_export_dir/warmed.sqsh"'
        verify_and_publish = start + batch.split(start, 1)[1].split('    echo "Saved warmed', 1)[0]
        export_dir = Path(self.workdir) / "export"
        export_dir.mkdir()
        (export_dir / "warmed.sqsh").write_bytes(b"image")
        for success in (False, True):
            with self.subTest(success=success):
                status, _, stderr = self.run_shell(
                    "set -euo pipefail\nnodes=(node0)\n"
                    'srun() { printf \'%s\\0\' "$@" >&2; return "$VERIFY_STATUS"; }\n' + verify_and_publish,
                    env={
                        "cache_export_dir": str(export_dir),
                        "warm_cache_helper": "helper code",
                        "VERIFY_STATUS": "0" if success else "1",
                    },
                )
                self.assertEqual(status, 0 if success else 1, stderr)
                args = stderr.rstrip("\0").split("\0")
                self.assertIn(f"--container-image={export_dir}/warmed.sqsh", args)
                self.assertFalse(any(arg.startswith("--container-name") for arg in args))
                self.assertEqual(args[-4:], ["python3", "-c", "helper code", "verify"])
                self.assertEqual(destination.exists(), success)

    def test_eval_arguments_survive_generated_shell(self) -> None:
        """Both Gym stages receive structured overrides and shell characters literally."""
        overrides = (
            "++agent.datasets=[{name:smoke,type:benchmark,jsonl_fpath:data/smoke.jsonl,num_repeats:2}]",
            "++description=two words, 'quotes', and \"double quotes\"",
            "++literal=$(printf expanded)`printf expanded`$USER;*?[abc]",
            "++multiline=first\nsecond",
            "",
        )
        for stage in ("prepare", "run"):
            with self.subTest(stage=stage):
                args = self.eval_arguments(*overrides, stage=stage)
                self.assertEqual(args[: 4 + len(overrides)], ["eval", stage, "--config", "benchmark.yaml", *overrides])

    def settings(self, args, key):
        return [arg for arg in args if arg.lstrip("+").startswith(key + "=")]

    def test_explicit_input_reaches_both_gym_stages(self) -> None:
        for override in (
            ("++input_jsonl_fpath=/shared/mixed tasks.jsonl",),
            ("--input", "/shared/mixed tasks.jsonl"),
        ):
            for stage in ("prepare", "run"):
                with self.subTest(override=override, stage=stage):
                    args = self.eval_arguments(*override, stage=stage)
                    self.assertEqual(args[4 : 4 + len(override)], list(override))

    def test_metrics_arguments_survive_folded_line_continuations(self) -> None:
        command, _ = self.generate_commands(env={"NUM_PREFILL_NODES": "1", "NUM_DECODE_NODES": "1"})
        start = 'read -r -a nodes <<< "$ALL_NODES"'
        setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
        # Reproduce the extra space arguments observed when continuation newlines are folded during launch.
        setup = setup.replace("\\\n", "\\ ")
        config_path = Path(self.workdir) / "metrics.yaml"
        status, _, stderr = self.run_shell(
            "set -euo pipefail\n" + setup,
            env={"inference_metrics_config": str(config_path), "ALL_NODES": "node0 node1"},
        )
        self.assertEqual(status, 0, stderr)
        metrics = json.loads(config_path.read_text())["inference_metrics"]
        self.assertEqual(
            metrics["endpoints"],
            {"node0": "http://node0:8001/metrics", "node1": "http://node1:8001/metrics"},
        )

    def test_mooncake_metrics_endpoint_uses_only_master_node(self) -> None:
        for mode in ("independent", "coupled"):
            for enabled in ("0", "1"):
                with self.subTest(mode=mode, enabled=enabled), TemporaryDirectory() as temporary_dir:
                    command, _ = self.generate_commands(
                        env={"VLLM_PD_DEPLOYMENT_MODE": mode, "ENABLE_MOONCAKE": enabled}
                    )
                    start = 'read -r -a nodes <<< "$ALL_NODES"'
                    setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
                    config_path = Path(temporary_dir) / "metrics.yaml"
                    status, _, stderr = self.run_shell(
                        setup, env={"inference_metrics_config": str(config_path), "ROUTER_NODE": "separate-router"}
                    )
                    self.assertEqual(status, 0, stderr)
                    metrics = yaml.safe_load(config_path.read_text())["inference_metrics"]
                    self.assertEqual(len(metrics["endpoints"]), 8 if mode == "independent" else 2)
                    if enabled == "1":
                        self.assertEqual(metrics["mooncake_endpoint"], "http://node0:9003/metrics")
                    else:
                        self.assertNotIn("mooncake_endpoint", metrics)

    def test_mooncake_disk_metrics_include_headless_nodes(self) -> None:
        for mode in ("independent", "coupled"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                command, _ = self.generate_commands(
                    env={
                        "VLLM_PD_DEPLOYMENT_MODE": mode,
                        "ENABLE_MOONCAKE": "1",
                        "ENABLE_MOONCAKE_DISK_OFFLOAD": "1",
                        "MOONCAKE_SSD_PATH": "/ssd",
                    }
                )
                start = 'read -r -a nodes <<< "$ALL_NODES"'
                setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
                path = Path(directory) / "metrics.yaml"
                status, _, stderr = self.run_shell(setup, env={"inference_metrics_config": str(path)})
                self.assertEqual(status, 0, stderr)
                metrics = yaml.safe_load(path.read_text())["inference_metrics"]
                self.assertEqual(
                    metrics["mooncake_client_endpoints"],
                    {f"ssd{i}": f"http://node{i}:9300/metrics" for i in range(8)},
                )

    MULTINODE_ENV = {
        "VLLM_MODE": "aggregated",
        "VLLM_AGGREGATED_MULTINODE": "1",
        "NUM_NODES": "4",
        "NUM_PREFILL_NODES": "",
        "NUM_DECODE_NODES": "",
    }

    def test_multinode_aggregated_metrics_scrape_only_the_api_node(self) -> None:
        """One multi-node engine has one API server on node 0; the headless ranks expose nothing to scrape."""
        for env, expected in ((self.MULTINODE_ENV, 1), ({"VLLM_MODE": "aggregated", "NUM_NODES": "4"}, 8)):
            with self.subTest(env=env), TemporaryDirectory() as temporary_dir:
                command, _ = self.generate_commands(env=env)
                start = 'read -r -a nodes <<< "$ALL_NODES"'
                setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
                config_path = Path(temporary_dir) / "metrics.yaml"
                status, _, stderr = self.run_shell(
                    setup, env={"inference_metrics_config": str(config_path), "ROUTER_NODE": "separate-router"}
                )
                self.assertEqual(status, 0, stderr)
                endpoints = yaml.safe_load(config_path.read_text())["inference_metrics"]["endpoints"]
                self.assertEqual(len(endpoints), expected)
                if expected == 1:
                    [endpoint] = endpoints.values()
                    self.assertRegex(endpoint, r"^http://node0:\d+/metrics$")

    def test_multinode_warmup_waits_for_node_zero_but_dumps_every_node(self) -> None:
        """Readiness names only the API node; the headless ranks' compiled caches are still exported."""
        env = self.MULTINODE_ENV | {"SAVE_WARMED_CONTAINER": f"{self.workdir}/new.sqsh"}
        _, _, batch, _ = self.capture_submission(env=env)

        wait_start = "    cache_urls=()"
        discovery = wait_start + batch.split(wait_start, 1)[1].split('    python3 -c "$warm_cache_helper" wait', 1)[0]
        status, stdout, stderr = self.run_shell(
            "set -euo pipefail\nnodes=(node0 node1 node2 node3)\n"
            + discovery
            + "printf '%s\\n' \"${cache_urls[@]}\"\n"
        )
        self.assertEqual(status, 0, stderr)
        self.assertEqual(len(stdout.split()), 1)
        self.assertTrue(stdout.startswith("http://node0:"), stdout)

        dump_start = '    echo "Stopping vLLM before collecting warmed caches"'
        transfer = (
            dump_start + batch.split(dump_start, 1)[1].split('    test -s "$cache_export_dir/warmed.sqsh"', 1)[0]
        )
        status, _, stderr = self.run_shell(
            "set -euo pipefail\nnodes=(node0 node1 node2 node3)\nworker_container=test\nserver_step=123\n"
            f"cache_export_dir={shlex.quote(self.workdir)}\n"
            "kill() { :; }\nwait() { :; }\n"
            "srun() { printf '%s\\0' \"$@\" >&2; printf '\\0' >&2; }\n" + transfer,
            env={"warm_cache_helper": "helper code"},
        )
        self.assertEqual(status, 0, stderr)
        calls = [call.split("\0") for call in stderr.removesuffix("\0\0").split("\0\0")]
        self.assertEqual(len(calls), 5)  # a dump on each of the four nodes, then the install
        self.assertEqual(
            [c[c.index("--nodelist=node%d" % n)] for n, c in enumerate(calls[:4])],
            [f"--nodelist=node{n}" for n in range(4)],
        )
        # Node 0 must hold a real warm cache; the headless ranks may hold only compiled artifacts, so only they may be empty.
        dump_args = [c[c.index("dump") + 1 :] for c in calls[:4]]
        self.assertNotIn("--allow-empty", dump_args[0])
        for args in dump_args[1:]:
            self.assertEqual([a for a in args if a != "--allow-empty"][0], "--output")
            self.assertIn("--allow-empty", args)
            self.assertEqual(len(args), 3)  # --output PATH --allow-empty, nothing else
        self.assertNotIn("dump", calls[4])  # the install step

    def test_mooncake_storage_modes_and_cleanup(self) -> None:
        """Execute generated setup with stub services; SSD work requires explicit opt-in."""
        cases = (
            ({}, False, False, 180000),
            ({"ENABLE_MOONCAKE": "1"}, True, False, 180000),
            ({"ENABLE_MOONCAKE": "1", "MOONCAKE_EVICTION_HIGH_WATERMARK": "0.85"}, True, False, 180000),
            ({"ENABLE_MOONCAKE": "1", "MOONCAKE_EVICTION_HIGH_WATERMARK": "0"}, True, False, 180000),
            ({"ENABLE_MOONCAKE": "1", "MOONCAKE_EVICTION_HIGH_WATERMARK": "1.0"}, True, False, 180000),
            ({"ENABLE_MOONCAKE": "1", "MOONCAKE_CACHE_TRACE": "1"}, True, False, 180000),
            (
                {"ENABLE_MOONCAKE": "1", "ENABLE_MOONCAKE_DISK_OFFLOAD": "0", "MOONCAKE_SSD_PATH": "invalid path"},
                True,
                False,
                180000,
            ),
            ({"ENABLE_MOONCAKE_DISK_OFFLOAD": "1", "MOONCAKE_SSD_PATH": "/ssd"}, True, True, 30000),
            (
                {"VLLM_MODE": "aggregated", "ENABLE_MOONCAKE_DISK_OFFLOAD": "1", "MOONCAKE_SSD_PATH": "/ssd"},
                True,
                True,
                30000,
            ),
            (
                {
                    "ENABLE_MOONCAKE_DISK_OFFLOAD": "1",
                    "MOONCAKE_SSD_PATH": "/ssd",
                    "MOONCAKE_DEFAULT_KV_LEASE_TTL": "180000",
                    "MOONCAKE_CPU_CACHE_GIB": "100",
                    "MOONCAKE_DISK_QUOTA_GIB": "200",
                    "MOONCAKE_EVICTION_HIGH_WATERMARK": "0.85",
                    "MOONCAKE_OFFLOAD_WRITE_WORKERS": "2",
                },
                True,
                True,
                180000,
            ),
        ) + tuple(
            (
                {"ENABLE_MOONCAKE": "1", "ENABLE_MOONCAKE_DISK_OFFLOAD": str(int(disk)), "MOONCAKE_SSD_PATH": "/ssd"}
                | network,
                True,
                disk,
                30000 if disk else 180000,
            )
            for disk in (False, True)
            for network in (
                {"MOONCAKE_DEVICE_NAMES": "mlx5_7,mlx5_8", "WITH_NVIDIA_PEERMEM": "1"},
                {"MOONCAKE_DEVICE_NAMES": "rdma_vf_rail0,rdma_vf_rail1,rdma_vf_rail2,rdma_vf_rail3"},
                {"MOONCAKE_DEVICE_NAMES": ""},
                {"MOONCAKE_DEVICE_NAMES": "mlx5_7,mlx5_8", "MC_TE_FILTERS": "mlx5_8"},
                {"MOONCAKE_DEVICE_NAMES": "mlx5_7", "MC_TE_FILTERS": ""},
            )
        )
        stubs = r"""
set -euo pipefail
nodes=(node0)
this_node_hostname=node0
cleanup_prefill_profile() { :; }
uv() { :; }
curl() { :; }
findmnt() { touch "$TEST_STATE_DIR/disk-checked"; printf 'ext4\n'; }
mktemp() { command mktemp -d "$TEST_STATE_DIR/ssd.XXXXXX"; }
mooncake_master() {
    printenv MOONCAKE_CACHE_TRACE > "$TEST_STATE_DIR/master-trace"
    printf '%s\n' "$MC_TE_FILTERS" "$WITH_NVIDIA_PEERMEM" > "$TEST_STATE_DIR/network-env"
    printf '%s\n' "$@" > "$TEST_STATE_DIR/master-args"
    exec "$TEST_SLEEP" 30
}
mooncake_client() {
    printf '%s\n' "$@" > "$TEST_STATE_DIR/owner-args"
    printf '%s\n' "$MOONCAKE_OFFLOAD_FILE_STORAGE_PATH" > "$TEST_STATE_DIR/disk-dir"
    printenv MOONCAKE_OFFLOAD_WRITE_WORKERS > "$TEST_STATE_DIR/write-workers"
    printf '%s\n' "$MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE" > "$TEST_STATE_DIR/disk-quota"
    exec "$TEST_SLEEP" 30
}
python3() {
    if [[ "$1" == -c ]]; then
        if [[ "$2" == *get_ip* ]]; then printf '127.0.0.1\n'; fi
    else
        cat >/dev/null
        if [[ $# == 3 ]]; then
            until [[ -s "$TEST_STATE_DIR/disk-quota" ]]; do "$TEST_SLEEP" 0.01; done
        fi
    fi
}
"""
        for env, enabled, disk, ttl in cases:
            with self.subTest(env=env), TemporaryDirectory(dir=self.workdir) as directory:
                _, worker, batch, calls = self.capture_submission(env=env)
                self.assertIn(f"export ENABLE_MOONCAKE={int(enabled)}\n", worker)
                status, _, stderr = self.run_shell('bash -n -c "$1"', worker)
                self.assertEqual(status, 0, stderr)
                start = 'mooncake_pid=""'
                setup = start + worker.split(start, 1)[1].split("router_common_args=", 1)[0]
                exports = (
                    "\n".join(
                        line
                        for line in worker.splitlines()
                        if line.startswith(("export ENABLE_MOONCAKE=", "export MOONCAKE_CACHE_TRACE="))
                    )
                    + "\n"
                )
                # Wait for the stub to record argv before the EXIT trap shuts it down.
                inspect = "\nif (( ENABLE_MOONCAKE )); then\n"
                inspect += 'until [[ -s "$TEST_STATE_DIR/master-args" ]]; do "$TEST_SLEEP" 0.01; done\nfi\n'
                config = Path(directory) / "config.json"
                status, _, stderr = self.run_shell(
                    stubs + exports + setup + inspect,
                    env=env
                    | {
                        "MOONCAKE_CONFIG_PATH": str(config),
                        "TEST_STATE_DIR": directory,
                    },
                )
                self.assertEqual(status, 0, stderr)
                self.assertEqual(config.exists(), enabled)
                self.assertEqual("--mem=0" in calls[0], enabled)
                self.assertEqual((Path(directory) / "disk-checked").exists(), disk)
                self.assertEqual((Path(directory) / "owner-args").exists(), disk)
                # Disk offload uses the configured path inside the container;
                # the launcher does not add a host SSD bind mount.
                self.assertIn('--container-mounts="/test:/test" ', batch)
                if not enabled:
                    self.assertFalse((Path(directory) / "master-args").exists())
                    continue
                settings = json.loads(config.read_text())
                devices = env.get("MOONCAKE_DEVICE_NAMES", "mlx5_0,mlx5_1,mlx5_3,mlx5_4")
                self.assertEqual(settings["device_name"], devices)
                self.assertEqual(
                    (Path(directory) / "network-env").read_text().splitlines(),
                    [env.get("MC_TE_FILTERS", devices), env.get("WITH_NVIDIA_PEERMEM", "0")],
                )
                self.assertEqual(settings["mode"], "standalone-store" if disk else "embedded")
                self.assertEqual(settings["global_segment_size"], 0 if disk else "150GB")
                self.assertEqual(settings["enable_offload"], disk)
                master = (Path(directory) / "master-args").read_text().splitlines()
                self.assertEqual(
                    (Path(directory) / "master-trace").read_text().strip(), env.get("MOONCAKE_CACHE_TRACE", "0")
                )
                self.assertIn(f"-default_kv_lease_ttl={ttl}", master)
                watermark = env.get("MOONCAKE_EVICTION_HIGH_WATERMARK", "0.7" if disk else "0.9")
                self.assertIn(f"-eviction_high_watermark_ratio={watermark}", master)
                self.assertIn(f"-enable_offload={str(disk).lower()}", master)
                log_level = 0 if disk or env.get("MOONCAKE_CACHE_TRACE") == "1" else 1
                self.assertIn(f"-minloglevel={log_level}", master)
                if disk:
                    owner = (Path(directory) / "owner-args").read_text().splitlines()
                    self.assertIn(f"--device_names={devices}", owner)
                    cpu_bytes = int(env.get("MOONCAKE_CPU_CACHE_GIB", "600")) * 1024**3
                    self.assertIn(f"--global_segment_size={cpu_bytes}", owner)
                    self.assertIn("--host=127.0.0.1:50053", owner)
                    self.assertIn("--enable_http_server=true", owner)
                    self.assertIn("--http_port=9300", owner)
                    self.assertEqual(
                        (Path(directory) / "write-workers").read_text().strip(),
                        env.get("MOONCAKE_OFFLOAD_WRITE_WORKERS", "1"),
                    )
                    quota = int((Path(directory) / "disk-quota").read_text())
                    self.assertEqual(quota, int(env.get("MOONCAKE_DISK_QUOTA_GIB", "512")) * 1024**3)
                    self.assertFalse(Path((Path(directory) / "disk-dir").read_text().strip()).exists())

    def test_mooncake_disk_offload_rejects_invalid_settings_before_submission(self) -> None:
        cases = (
            {"ENABLE_MOONCAKE_DISK_OFFLOAD": "yes"},
            {"ENABLE_MOONCAKE": "0"},
            {"MOONCAKE_SSD_PATH": ""},
            {"MOONCAKE_SSD_PATH": "/ssd/../other"},
            {"MOONCAKE_SSD_PATH": "/ssd,other:/mount"},
            {"MOONCAKE_CPU_CACHE_GIB": "0"},
            {"MOONCAKE_DISK_QUOTA_GIB": "1.5"},
            {"MOONCAKE_EVICTION_HIGH_WATERMARK": "-0.1"},
            {"MOONCAKE_EVICTION_HIGH_WATERMARK": "1.01"},
            {"MOONCAKE_EVICTION_HIGH_WATERMARK": "nan"},
            {"MOONCAKE_EVICTION_HIGH_WATERMARK": "0.7; false"},
            {"MOONCAKE_OFFLOAD_WRITE_WORKERS": "0"},
            {"MOONCAKE_OFFLOAD_WRITE_WORKERS": "-1"},
            {"MOONCAKE_OFFLOAD_WRITE_WORKERS": "1.5"},
            {"MOONCAKE_OFFLOAD_WRITE_WORKERS": "2; false"},
            {"MOONCAKE_OFFLOAD_WRITE_WORKERS": "2147483648"},
            {"MOONCAKE_OFFLOAD_WRITE_WORKERS": "99999999999999999999999"},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                status, stdout, _ = self.run_shell(
                    'sbatch() { echo UNEXPECTED_SUBMISSION; }; source "$1"',
                    str(SCRIPT),
                    env={"ENABLE_MOONCAKE_DISK_OFFLOAD": "1", "MOONCAKE_SSD_PATH": "/ssd"} | overrides,
                )
                self.assertNotEqual(status, 0)
                self.assertNotIn("UNEXPECTED_SUBMISSION", stdout)

    def model_arguments(
        self, *, config_path: Path, enable_mooncake: bool, rank: int = 0, engines_per_node: int = 1
    ) -> list[list[str]]:
        _, command = self.generate_commands(
            env={
                "VLLM_CONFIG": str(config_path),
                "ENABLE_MOONCAKE": str(int(enable_mooncake)),
                "VLLM_ENGINES_PER_NODE": str(engines_per_node),
            }
        )
        # Execute model setup without installing packages or starting services.
        setup = command.split("# Increase the number of file descriptors", 1)[0]
        inspect = r"""
printf '%s\0' "${VLLM_COMMON_ARGS[@]}" ''
printf '%s\0' "${VLLM_PREFILL_ARGS[@]}" ''
printf '%s\0' "${VLLM_DECODE_ARGS[@]}" ''
"""
        # Real jobs pass ROUTER_NODE only to evaluation workers, not serving workers.
        status, stdout, stderr = self.run_shell(setup + inspect, env={"SLURM_PROCID": str(rank), "ROUTER_NODE": ""})
        self.assertEqual(status, 0, stderr)
        return [args.split("\0") for args in stdout.removesuffix("\0\0").split("\0\0")]

    def test_mooncake_preserves_every_model_connector_and_other_arguments(self) -> None:
        """The store toggle starts services; recipes own their connector settings."""
        recipes = sorted((SCRIPT.parent / "vllm_configs").glob("*.sh"))
        self.assertTrue(recipes)
        for config_path in recipes:
            # The TP1 Nano recipe refuses to serve unless the job runs four engines per node.
            engines_per_node = 4 if config_path.name == "nemotron_3.5_lightning.sh" else 1
            for rank in (0, 4):
                with self.subTest(model=config_path.name, rank=rank):
                    original = self.model_arguments(
                        config_path=config_path, enable_mooncake=False, rank=rank, engines_per_node=engines_per_node
                    )
                    with_store = self.model_arguments(
                        config_path=config_path, enable_mooncake=True, rank=rank, engines_per_node=engines_per_node
                    )
                    self.assertEqual(len(original), 3)
                    self.assertTrue(original[0])
                    for role_args in original[1:]:
                        self.assertIn("--kv-transfer-config", role_args)
                    self.assertEqual(with_store, original)

    def test_mooncake_handles_common_equals_form_and_existing_multiconnector(self) -> None:
        """Preserve an existing store's settings and support transfer configs in common args."""
        nixl = {"kv_connector": "NixlConnector", "kv_role": "kv_both"}
        multi = {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "connectors": [
                    nixl,
                    {
                        "kv_connector": "MooncakeStoreConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"load_async": False, "save_decode_cache": True},
                    },
                ],
            },
        }
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / "model config.sh"
            config_path.write_text(
                f"VLLM_COMMON_ARGS=({shlex.quote('--kv-transfer-config=' + json.dumps(nixl))})\n"
                f"VLLM_PREFILL_ARGS=(--kv-transfer-config {shlex.quote(json.dumps(multi))})\n"
                "VLLM_DECODE_ARGS=(--unrelated 'value with spaces')\n"
            )
            for rank in (0, 4):
                with self.subTest(rank=rank):
                    common, prefill, decode = self.model_arguments(
                        config_path=config_path, enable_mooncake=True, rank=rank
                    )
                    self.assertEqual(common, ["--kv-transfer-config=" + json.dumps(nixl)])
                    self.assertEqual(prefill, ["--kv-transfer-config", json.dumps(multi)])
                    self.assertEqual(decode, ["--unrelated", "value with spaces"])

    def serving_arguments(
        self,
        command: str,
        *,
        rank: int,
        coupled_head: bool = False,
        env: dict[str, str] | None = None,
        extra_stubs: str = "",
    ) -> tuple[str, str, list[str], list[str]]:
        # Record argv separately for vLLM and the router; marker files synchronize startup.
        stubs = r"""
VLLM_COMMON_ARGS=(--common-test 'value with spaces')
VLLM_PREFILL_ARGS=(--prefill-test producer)
VLLM_DECODE_ARGS=(--decode-test consumer)
vllm() {
    printf '%s\0' "${VLLM_NIXL_SIDE_CHANNEL_HOST:-}" "${VLLM_NIXL_SIDE_CHANNEL_PORT:-}" "$@"
    touch "$TEST_STATE_DIR/service-ready"
    if [[ "$TEST_COUPLED_HEAD" == 1 ]]; then
        while true; do "$TEST_SLEEP" 0.01; done
    fi
    if (( SLURM_PROCID == 0 )); then
        while [[ ! -f "$TEST_STATE_DIR/router-ready" ]]; do "$TEST_SLEEP" 0.01; done
    fi
}
vllm-router() {
    printf '%s\0' "$@" >&2
    touch "$TEST_STATE_DIR/router-ready"
    if [[ "$TEST_COUPLED_HEAD" == 1 ]]; then
        while [[ ! -f "$TEST_STATE_DIR/service-ready" ]]; do "$TEST_SLEEP" 0.01; done
        kill -TERM "$$"
    else
        # Independent mode checks router liveness before starting vLLM.
        while true; do "$TEST_SLEEP" 0.01; done
    fi
}
sleep() { "$TEST_SLEEP" 0.01; }
hostname() { printf 'node%s\n' "$SLURM_PROCID"; }
"""
        with TemporaryDirectory(prefix="gym-serving-args-") as state_dir:
            status, stdout, stderr = self.run_shell(
                stubs + extra_stubs + command,
                env=(env or {})
                | {
                    "SLURM_PROCID": str(rank),
                    "TEST_STATE_DIR": state_dir,
                    "TEST_COUPLED_HEAD": str(int(coupled_head)),
                },
            )
        self.assertEqual(status, 143 if coupled_head else 0, stderr)
        host, nixl_port, *vllm_args = stdout.rstrip("\0").split("\0")
        router_args = stderr.rstrip("\0").split("\0") if stderr else []
        return host, nixl_port, vllm_args, router_args

    def assert_router_arguments(self, args: list[str], prefill_urls: list[str], decode_urls: list[str]) -> None:
        expected = {
            "--prefill-policy": "cache_aware",
            "--decode-policy": "cache_aware",
            "--host": "node0",
            "--port": "8000",
            "--intra-node-data-parallel-size": "1",
            "--request-timeout-secs": "86400",
            "--log-level": "error",
            "--prometheus-host": "0.0.0.0",
            "--prometheus-port": "29000",
            "--worker-startup-timeout-secs": "1800",
        }
        self.assertEqual(args.count("--vllm-pd-disaggregation"), 1)
        args = [arg for arg in args if arg != "--vllm-pd-disaggregation"]
        # URL options may precede or follow the common options; retain their tier order.
        for flag, urls in (("--prefill", prefill_urls), ("--decode", decode_urls)):
            actual_urls = []
            remaining = []
            i = 0
            while i < len(args):
                if args[i] == flag:
                    actual_urls.append(args[i + 1])
                    i += 2
                else:
                    remaining.append(args[i])
                    i += 1
            self.assertEqual(actual_urls, urls)
            args = remaining
        self.assertEqual(len(args), 2 * len(expected))
        self.assertEqual(dict(zip(args[::2], args[1::2], strict=True)), expected)

    def test_independent_mode_preserves_per_node_engines(self) -> None:
        """Independent mode runs one engine per node and routes requests to each tier."""
        for mode in (None, "independent"):
            for prefill_count, decode_count in ((1, 1), (1, 4), (4, 4)):
                env = {"NUM_PREFILL_NODES": str(prefill_count), "NUM_DECODE_NODES": str(decode_count)}
                if mode is not None:
                    env["VLLM_PD_DEPLOYMENT_MODE"] = mode
                _, command = self.generate_commands(env=env)
                for rank in range(prefill_count + decode_count):
                    with self.subTest(mode=mode, prefill=prefill_count, decode=decode_count, rank=rank):
                        host, nixl_port, args, router = self.serving_arguments(command, rank=rank, env=env)
                        is_prefill = rank < prefill_count
                        self.assertEqual(host, f"node{rank}")
                        self.assertEqual(nixl_port, "5600" if is_prefill else "5700")
                        self.assertEqual(
                            args,
                            [
                                "serve",
                                "/test/model",
                                "--served-model-name",
                                "/test/model",
                                "--common-test",
                                "value with spaces",
                                "--prefill-test" if is_prefill else "--decode-test",
                                "producer" if is_prefill else "consumer",
                                "--host",
                                f"node{rank}",
                                "--port",
                                "8001",
                            ],
                        )
                        if rank == 0:
                            self.assert_router_arguments(
                                router,
                                [f"http://node{i}:8001" for i in range(prefill_count)],
                                [f"http://node{i}:8001" for i in range(prefill_count, prefill_count + decode_count)],
                            )
                        else:
                            self.assertEqual(router, [])

    def test_aggregated_submission_preserves_node_count(self) -> None:
        """Aggregated allocation uses NUM_NODES, including its one-node default."""
        for count in (None, 3):
            for eval_args in ((), ("--config", "benchmark.yaml")):
                with self.subTest(count=count, evaluation=bool(eval_args)):
                    env = {"VLLM_MODE": "aggregated", "NUM_PREFILL_NODES": "", "NUM_DECODE_NODES": ""}
                    if count is not None:
                        env["NUM_NODES"] = str(count)
                    _, _, batch, calls = self.capture_submission(*eval_args, env=env)
                    self.assertEqual(len(calls), 2 if eval_args else 1)
                    self.assertIn(f"--nodes={count or 1}", calls[0])
                    self.assertIn(f"--segment={count or 1}", calls[0])
                    self.assertIn(f"--ntasks={count or 1}", batch)

    def test_aggregated_coupled_combination_is_rejected(self) -> None:
        """Reject unsupported multi-node aggregated execution before submitting jobs."""
        status, stdout, stderr = self.run_shell(
            'sbatch() { printf "unexpected-submission\\n"; }; source "$@"',
            str(SCRIPT),
            env={"VLLM_MODE": "aggregated", "VLLM_PD_DEPLOYMENT_MODE": "coupled"},
        )
        self.assertEqual(status, 1)
        self.assertNotIn("unexpected-submission", stdout)
        self.assertIn("VLLM_MODE=aggregated does not support VLLM_PD_DEPLOYMENT_MODE=coupled", stderr)

    def run_independent_services(
        self,
        *,
        mode: str,
        rank: int = 0,
        exit_role: str | None = None,
        engines_per_node: int = 4,
        exit_status: int = 7,
        visible_gpus: str = "GPU-d,GPU-b,GPU-a,GPU-c",
        shutdown_signal: str = "",
        profile: bool = False,
        shutdown_before_registration: bool = False,
        config_path: Path | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> tuple[int, str, str, dict[str, list[str]]]:
        """Execute generated commands with mock services, recording argv and GPU assignments."""
        gpu_groups = {
            1: (visible_gpus,),
            2: ("GPU-d,GPU-b", "GPU-a,GPU-c"),
            4: ("GPU-d", "GPU-b", "GPU-a", "GPU-c"),
        }[engines_per_node]
        with TemporaryDirectory(prefix="gym-engines-") as directory:
            root = Path(directory)
            config = root / "model.sh"
            config.write_text(
                "VLLM_COMMON_ARGS=(--tensor-parallel-size=4 --pipeline-parallel-size 2 "
                "--data-parallel-size=8 --data-parallel-size-local 4 --api-server-count=2 "
                "--common-test 'value with spaces')\n"
                'VLLM_PREFILL_ARGS=(--prefill-test producer --kv-transfer-config \'{"kv_role":"kv_producer"}\')\n'
                'VLLM_DECODE_ARGS=(--decode-test consumer \'--kv-transfer-config={"kv_role":"kv_consumer"}\')\n'
            )
            env = {
                "VLLM_MODE": mode,
                "VLLM_ENGINES_PER_NODE": str(engines_per_node),
                "NUM_NODES": "1" if mode == "aggregated" else "2",
                "NUM_PREFILL_NODES": "1",
                "NUM_DECODE_NODES": "1",
                "ALL_NODES": "node0" if mode == "aggregated" else "node0 node1",
                "SLURM_PROCID": str(rank),
                "VLLM_CONFIG": str(config_path or config),
                "CUDA_VISIBLE_DEVICES": visible_gpus,
                "TEST_STATE_DIR": directory,
                "TEST_PYTHON": sys.executable,
                "MOONCAKE_CONFIG_PATH": str(root / "mooncake.json"),
                "TEST_EXIT_ROLE": exit_role or f"engine-{gpu_groups[min(1, len(gpu_groups) - 1)]}",
                "TEST_GPU_GROUPS": " ".join(gpu_groups),
                "TEST_EXIT_STATUS": str(exit_status),
                "TEST_SHUTDOWN_SIGNAL": shutdown_signal,
                "PROFILE_PREFILL": str(int(profile)),
                "PREFILL_PROFILE_DELAY_SECONDS": "0",
                "PREFILL_PROFILE_DIR": str(root / "profiles"),
            }
            env.update(env_overrides or {})
            _, command, _, submissions = self.capture_submission(env=env)
            self.assertIn(f"--nodes={env['NUM_NODES']}", submissions[0])
            if shutdown_before_registration:
                # Force a signal in the fork/PID-registration window without timing sleeps.
                registration = '            worker_pids+=("$!")'
                self.assertEqual(command.count(registration), 1)
                interrupt = r"""
            if (( engine_index == 3 )); then
                while [[ ! -f "$TEST_STATE_DIR/engine-GPU-c-ready" ]]; do "$TEST_SLEEP" 0.01; done
                kill -s "$TEST_SHUTDOWN_SIGNAL" "$$"
            fi
"""
                command = command.replace(registration, interrupt + registration)
            stubs = r"""
run_service() {
    local role=$1
    trap 'printf "%s-stopped\n" "$role"; exit 0' TERM
    touch "$TEST_STATE_DIR/$role-ready"
    if [[ "$role" == "$TEST_EXIT_ROLE" ]]; then
        for gpu in $TEST_GPU_GROUPS; do
            while [[ ! -f "$TEST_STATE_DIR/engine-$gpu-ready" ]]; do "$TEST_SLEEP" 0.01; done
        done
        if [[ -z "$TEST_SHUTDOWN_SIGNAL" ]]; then
            return "$TEST_EXIT_STATUS"
        fi
        kill -s "$TEST_SHUTDOWN_SIGNAL" "$$"
    fi
    while true; do "$TEST_SLEEP" 0.01; done
}
vllm() {
    printf '%s\0' "$CUDA_VISIBLE_DEVICES" "${VLLM_NIXL_SIDE_CHANNEL_HOST:-}" \
        "${VLLM_NIXL_SIDE_CHANNEL_PORT:-}" "$@" > "$TEST_STATE_DIR/engine-$CUDA_VISIBLE_DEVICES.args"
    if [[ -n "${VLLM_RPC_BASE_PATH:-}" ]]; then
        # A child must inherit a writable directory, with no other engine's lookup endpoint.
        bash -c '
            set -eu
            mkdir "$VLLM_RPC_BASE_PATH/lookup-test"
            printf "%s" "$VLLM_RPC_BASE_PATH"
        ' > "$TEST_STATE_DIR/engine-$CUDA_VISIBLE_DEVICES.rpc"
    fi
    run_service "engine-$CUDA_VISIBLE_DEVICES"
}
vllm-router() {
    printf '%s\0' "$@" > "$TEST_STATE_DIR/router.args"
    run_service router
}
mooncake_master() { run_service mooncake; }
python3() {
    if [[ "$1" == -c && "$2" == 'from mooncake.engine'* ]]; then return 0; fi
    "$TEST_PYTHON" "$@"
}
nsys() {
    printf '%s\0' "$@" > "$TEST_STATE_DIR/profile-$CUDA_VISIBLE_DEVICES.args"
    while [[ ! -f "$TEST_STATE_DIR/profile-$CUDA_VISIBLE_DEVICES-started" ]]; do "$TEST_SLEEP" 0.01; done
    while [[ "$1" != vllm ]]; do shift; done
    "$@"
}
curl() {
    printf '%s\0' "${*: -1}" >> "$TEST_STATE_DIR/trigger-$CUDA_VISIBLE_DEVICES.args"
    if [[ "${*: -1}" == */start_profile ]]; then touch "$TEST_STATE_DIR/profile-$CUDA_VISIBLE_DEVICES-started"; fi
}
hostname() { printf 'node%s\n' "$SLURM_PROCID"; }
sleep() { "$TEST_SLEEP" 0.01; }
"""
            status, stdout, stderr = self.run_shell(stubs + command, env=env)
            recorded = {p.stem: p.read_text().rstrip("\0").split("\0") for p in root.glob("*.args")}
            rpc_paths = {p.stem: Path(p.read_text()) for p in root.glob("*.rpc")}
            if engines_per_node > 1:
                self.assertEqual(set(rpc_paths), {name for name in recorded if name.startswith("engine-")})
                self.assertEqual(len(set(rpc_paths.values())), len(rpc_paths))
            for path in rpc_paths.values():
                self.assertFalse(path.exists(), f"Leaked engine RPC directory: {path}")
                self.assertFalse(path.parent.exists(), f"Leaked launcher RPC directory: {path.parent}")
            return status, stdout, stderr, recorded

    def test_independent_engines_have_distinct_gpus_ports_rpc_paths_and_router_endpoints(self) -> None:
        for engines_per_node in (2, 4):
            gpu_groups = (
                ("GPU-d,GPU-b", "GPU-a,GPU-c") if engines_per_node == 2 else ("GPU-d", "GPU-b", "GPU-a", "GPU-c")
            )
            for mode in ("aggregated", "pd"):
                for rank in (0,) if mode == "aggregated" else (0, 1):
                    with self.subTest(engines=engines_per_node, mode=mode, rank=rank):
                        status, stdout, stderr, recorded = self.run_independent_services(
                            engines_per_node=engines_per_node, mode=mode, rank=rank
                        )
                        self.assertEqual(status, 7, stderr)
                        for index, gpu in enumerate(gpu_groups):
                            device, host, nixl_port, *args = recorded[f"engine-{gpu}"]
                            self.assertEqual((device, host), (gpu, f"node{rank}"))
                            self.assertEqual(nixl_port, str((5700 if mode == "pd" and rank == 1 else 5600) + index))
                            self.assertEqual(args[args.index("--port") + 1], str(8001 + index))
                            for flag in (
                                "--tensor-parallel-size",
                                "--pipeline-parallel-size",
                                "--data-parallel-size",
                                "--data-parallel-size-local",
                                "--api-server-count",
                            ):
                                self.assertEqual(args.count(flag), 1)
                                self.assertEqual(
                                    args[args.index(flag) + 1],
                                    str(4 // engines_per_node) if flag == "--tensor-parallel-size" else "1",
                                )
                                self.assertFalse(any(arg.startswith(flag + "=") for arg in args))
                            self.assertEqual(args[args.index("--common-test") + 1], "value with spaces")
                            if mode == "aggregated":
                                self.assertFalse(any(arg.startswith("--kv-transfer-config") for arg in args))
                            elif rank == 0:
                                self.assertIn("--prefill-test", args)
                                self.assertEqual(
                                    json.loads(args[args.index("--kv-transfer-config") + 1])["kv_role"], "kv_producer"
                                )
                            else:
                                self.assertIn("--decode-test", args)
                                self.assertIn('--kv-transfer-config={"kv_role":"kv_consumer"}', args)
                            if gpu != gpu_groups[1]:
                                self.assertIn(f"engine-{gpu}-stopped", stdout)
                        if rank == 0:
                            router = recorded["router"]
                            if mode == "pd":
                                self.assert_router_arguments(
                                    router,
                                    [f"http://node0:{port}" for port in range(8001, 8001 + engines_per_node)],
                                    [f"http://node1:{port}" for port in range(8001, 8001 + engines_per_node)],
                                )
                            else:
                                self.assertEqual(
                                    router[router.index("--worker-urls") + 1 :],
                                    [f"http://node0:{port}" for port in range(8001, 8001 + engines_per_node)],
                                )
                            self.assertIn("router-stopped", stdout)
                        else:
                            self.assertNotIn("router", recorded)

    def test_combined_dp_groups_preserve_store_connector(self) -> None:
        config = Path(self.workdir) / "combined-store.sh"
        store = json.dumps(
            {
                "kv_connector": "MooncakeStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"lookup_newest_state": True},
            }
        )
        config.write_text(
            f"VLLM_COMMON_ARGS=(--kv-transfer-config {shlex.quote(store)})\n"
            "VLLM_AGGREGATED_ARGS=(--tensor-parallel-size 4 --data-parallel-size 2 "
            "--data-parallel-size-local 1 --data-parallel-hybrid-lb --enable-expert-parallel)\n"
        )
        for rank in range(4):
            with self.subTest(rank=rank):
                status, _, stderr, recorded = self.run_independent_services(
                    mode="aggregated",
                    rank=rank,
                    engines_per_node=1,
                    config_path=config,
                    env_overrides={
                        "NUM_NODES": "4",
                        "ALL_NODES": "node0 node1 node2 node3",
                        "ENABLE_MOONCAKE": "1",
                    },
                )
                self.assertEqual(status, 7, stderr)
                args = recorded["engine-GPU-d,GPU-b,GPU-a,GPU-c"]
                self.assertEqual(args[args.index("--data-parallel-start-rank") + 1], str(rank % 2))
                self.assertEqual(args[args.index("--data-parallel-address") + 1], f"node{rank // 2 * 2}")
                self.assertEqual(args.count("--kv-transfer-config"), 1)
                connector = json.loads(args[args.index("--kv-transfer-config") + 1])
                self.assertEqual(connector["kv_connector"], "MooncakeStoreConnector")
                self.assertEqual(connector["kv_role"], "kv_both")
                self.assertTrue(connector["kv_connector_extra_config"]["lookup_newest_state"])

    def test_aggregated_mooncake_accepts_only_a_bidirectional_store(self) -> None:
        config = Path(self.workdir) / "store.sh"
        for connector, role, valid in (
            ("MooncakeStoreConnector", "kv_both", True),
            ("MooncakeStoreConnector", "kv_producer", False),
            ("MooncakeStoreConnector", "kv_consumer", False),
            ("NixlConnector", "kv_both", False),
            ("MultiConnector", "kv_both", False),
        ):
            for equals_form in (False, True):
                with self.subTest(connector=connector, role=role, equals_form=equals_form):
                    value = json.dumps({"kv_connector": connector, "kv_role": role})
                    flag = (
                        shlex.quote("--kv-transfer-config=" + value)
                        if equals_form
                        else ("--kv-transfer-config " + shlex.quote(value))
                    )
                    config.write_text(f"VLLM_COMMON_ARGS=({flag})\nVLLM_AGGREGATED_ARGS=(--tensor-parallel-size 4)\n")
                    status, _, stderr, recorded = self.run_independent_services(
                        mode="aggregated",
                        engines_per_node=1,
                        config_path=config,
                        env_overrides={"ENABLE_MOONCAKE": "1"},
                    )
                    if valid:
                        self.assertEqual(status, 7, stderr)
                        args = recorded["engine-GPU-d,GPU-b,GPU-a,GPU-c"]
                        self.assertEqual(args[args.index("--kv-transfer-config") + 1], value)
                    else:
                        self.assertEqual(status, 1, stderr)
                        self.assertIn("Aggregated Mooncake requires MooncakeStoreConnector", stderr)
                        self.assertFalse(any(name.startswith("engine-") for name in recorded))

    def test_aggregated_tp4_dp2_groups(self) -> None:
        config = Path(self.workdir) / "combined.sh"
        config.write_text(
            "VLLM_COMMON_ARGS=(--trust-remote-code)\n"
            "VLLM_AGGREGATED_ARGS=(--tensor-parallel-size 4 --data-parallel-size 2 "
            "--data-parallel-size-local 1 --data-parallel-hybrid-lb --enable-expert-parallel)\n"
        )
        env = {
            "VLLM_MODE": "aggregated",
            "VLLM_CONFIG": str(config),
            "NUM_NODES": "4",
            "ALL_NODES": "node0 node1 node2 node3",
            "ENABLE_MOONCAKE": "0",
            "ENABLE_MOONCAKE_DISK_OFFLOAD": "0",
        }
        urls = [f"http://node{i}:8001" for i in range(4)]
        for rank in range(4):
            with self.subTest(rank=rank):
                status, _, stderr, recorded = self.run_independent_services(
                    mode="aggregated", rank=rank, engines_per_node=1, config_path=config, env_overrides=env
                )
                self.assertEqual(status, 7, stderr)
                engines = [args for key, args in recorded.items() if key.startswith("engine-")]
                self.assertEqual(len(engines), 1)
                [args] = engines
                self.assertEqual(args[0], "GPU-d,GPU-b,GPU-a,GPU-c")
                for flag, value in {
                    "--tensor-parallel-size": "4",
                    "--data-parallel-size": "2",
                    "--data-parallel-size-local": "1",
                    "--data-parallel-start-rank": str(rank % 2),
                    "--data-parallel-address": f"node{rank // 2 * 2}",
                    "--data-parallel-rpc-port": "13345",
                    "--host": f"node{rank}",
                    "--port": "8001",
                }.items():
                    self.assertEqual(args[args.index(flag) + 1], value)
                self.assertIn("--enable-expert-parallel", args)
                for flag in ("--headless", "--nnodes", "--kv-transfer-config", "--quantization", "--use-replayssm"):
                    self.assertNotIn(flag, args)
                if rank == 0:
                    router = recorded["router"]
                    self.assertNotIn("--vllm-pd-disaggregation", router)
                    self.assertEqual(router[router.index("--worker-urls") + 1 :], urls)

        # Every rank has an API: readiness and metrics must cover both groups.
        command, _, batch, _ = self.capture_submission(env=env)
        start = 'read -r -a nodes <<< "$ALL_NODES"'
        setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
        path = Path(self.workdir) / "metrics.yaml"
        status, _, stderr = self.run_shell(setup, env=env | {"inference_metrics_config": str(path)})
        self.assertEqual(status, 0, stderr)
        self.assertEqual(
            yaml.safe_load(path.read_text())["inference_metrics"]["endpoints"],
            {f"node{i}": f"{url}/metrics" for i, url in enumerate(urls)},
        )
        setup = "cache_urls=()" + batch.split("cache_urls=()", 1)[1].split("    python3 -c", 1)[0]
        status, stdout, stderr = self.run_shell(
            "nodes=(node0 node1 node2 node3)\n" + setup + '\nprintf "%s\\n" "${cache_urls[@]}"', env=env
        )
        self.assertEqual(status, 0, stderr)
        self.assertEqual(stdout.splitlines(), urls)

    def test_aggregated_dp_group_argument_forms_and_local_ranks(self) -> None:
        config = Path(self.workdir) / "aggregated-dp.sh"
        for args in (
            "--data-parallel-size 8 --data-parallel-size-local 4",
            "--data-parallel-size=8 --data-parallel-size-local=4",
            "-dp 8 -dpl 4",
        ):
            with self.subTest(args=args):
                config.write_text(
                    "VLLM_COMMON_ARGS=(--data-parallel-size 1)\n"
                    "VLLM_PREFILL_ARGS=(--data-parallel-size 99)\n"
                    f"VLLM_AGGREGATED_ARGS=({args})\n"
                )
                status, _, stderr, recorded = self.run_independent_services(
                    mode="aggregated",
                    rank=3,
                    engines_per_node=1,
                    config_path=config,
                    env_overrides={"NUM_NODES": "4", "ALL_NODES": "node0 node1 node2 node3"},
                )
                self.assertEqual(status, 7, stderr)
                [argv] = recorded.values()
                self.assertEqual(argv[argv.index("--data-parallel-start-rank") + 1], "4")
                self.assertEqual(argv[argv.index("--data-parallel-address") + 1], "node2")

    def test_aggregated_dp_groups_reject_invalid_layouts(self) -> None:
        config = Path(self.workdir) / "invalid-aggregated-dp.sh"
        for args, overrides, error in (
            ("-dp 2 -dpl 1", {"NUM_NODES": "3"}, "NUM_NODES must be a multiple"),
            ("-dp 2 -dpl 1", {"VLLM_AGGREGATED_MULTINODE": "1"}, "cannot be combined"),
            ("-dp 2 -dpl 1", {"ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE": "2"}, "vLLM balances local ranks"),
            ("-dp 3 -dpl 2", {}, "must be a multiple of data-parallel-size-local"),
            ("-dp 1 -dpl 2", {}, "must be a multiple of data-parallel-size-local"),
            ("-dp 2 -dpl 0", {}, "must be positive integers"),
            ("-dp 2 -dpl", {}, "must be positive integers"),
        ):
            with self.subTest(args=args, overrides=overrides):
                # Exercise the prefill fallback as well as VLLM_AGGREGATED_ARGS above.
                config.write_text(f"VLLM_COMMON_ARGS=()\nVLLM_PREFILL_ARGS=({args})\n")
                env = {"VLLM_MODE": "aggregated", "NUM_NODES": "4", "VLLM_CONFIG": str(config)} | overrides
                _, command = self.generate_commands(env=env)
                status, _, stderr = self.run_shell(command, env=env)
                self.assertEqual(status, 1, stderr)
                self.assertIn(error, stderr)

    def test_independent_prefill_with_multinode_dp_decode(self) -> None:
        config = Path(self.workdir) / "multinode-decode.sh"
        env = {
            "NUM_NODES": "4",
            "NUM_PREFILL_NODES": "2",
            "NUM_DECODE_NODES": "2",
            "ALL_NODES": "node0 node1 node2 node3",
            "VLLM_PREFILL_ENGINES_PER_NODE": "4",
            "VLLM_DECODE_ENGINES_PER_NODE": "1",
        }
        for dp_args in (
            "--data-parallel-size 8 --data-parallel-size-local 4",
            "--data-parallel-size=8 --data-parallel-size-local=4",
            "-dp 8 -dpl 4",
        ):
            config.write_text(
                "VLLM_COMMON_ARGS=(--tensor-parallel-size 1 --pipeline-parallel-size 1 "
                "--data-parallel-size 4 --data-parallel-size-local 4)\n"
                "VLLM_PREFILL_ARGS=(--data-parallel-size 1 --data-parallel-size-local 1 "
                "--dwdp-config '{\"world_size\":4}')\n"
                f"VLLM_DECODE_ARGS=({dp_args} --enable-expert-parallel --api-server-count 1)\n"
            )
            for rank in (0, 2, 3):
                with self.subTest(dp_args=dp_args, rank=rank):
                    status, _, stderr, recorded = self.run_independent_services(
                        mode="pd",
                        rank=rank,
                        engines_per_node=4 if rank == 0 else 1,
                        config_path=config,
                        env_overrides=env,
                    )
                    self.assertEqual(status, 7, stderr)
                    engines = {key: args for key, args in recorded.items() if key.startswith("engine-")}
                    self.assertEqual(len(engines), 4 if rank == 0 else 1)
                    for args in engines.values():
                        self.assertNotIn("--headless", args)
                        if rank == 0:
                            self.assertNotIn("--data-parallel-start-rank", args)
                            self.assertEqual(args[args.index("--data-parallel-size") + 1], "1")
                        else:
                            self.assertEqual(args[0], "GPU-d,GPU-b,GPU-a,GPU-c")
                            self.assertEqual(args[args.index("--data-parallel-start-rank") + 1], str((rank - 2) * 4))
                            self.assertEqual(args[args.index("--data-parallel-address") + 1], "node2")
                            self.assertEqual(args[args.index("--data-parallel-rpc-port") + 1], "13346")
                            self.assertEqual(args[args.index("--port") + 1], "8001")
                            self.assertIn("--enable-expert-parallel", args)
                            for arg in shlex.split(dp_args):
                                self.assertIn(arg, args)
                    if rank == 0:
                        self.assert_router_arguments(
                            recorded["router"],
                            [f"http://node{node}:{8001 + engine}" for node in (0, 1) for engine in range(4)],
                            ["http://node2:8001", "http://node3:8001"],
                        )

    def test_multinode_decode_rejects_wrong_node_count_or_router_rank_expansion(self) -> None:
        config = Path(self.workdir) / "invalid-multinode-decode.sh"
        config.write_text(
            "VLLM_COMMON_ARGS=()\n"
            "VLLM_PREFILL_ARGS=()\n"
            "VLLM_DECODE_ARGS=(--data-parallel-size 8 --data-parallel-size-local 4)\n"
        )
        for overrides, error in (
            ({"NUM_DECODE_NODES": "3"}, "NUM_DECODE_NODES must be a multiple"),
            ({"ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE": "4"}, "vLLM balances local ranks"),
        ):
            with self.subTest(overrides=overrides):
                env = {"VLLM_CONFIG": str(config), "NUM_DECODE_NODES": "2"} | overrides
                _, command = self.generate_commands(env=env)
                status, _, stderr = self.run_shell(command, env=env)
                self.assertEqual(status, 1, stderr)
                self.assertIn(error, stderr)

    def test_tp4_three_decode_dp_groups(self) -> None:
        config = Path(self.workdir) / "tp4-decode-groups.sh"
        config.write_text(
            "VLLM_COMMON_ARGS=(--tensor-parallel-size 4 --enable-expert-parallel)\n"
            "VLLM_PREFILL_ARGS=(--data-parallel-size 1 --data-parallel-size-local 1)\n"
            "VLLM_DECODE_ARGS=(--data-parallel-size 2 --data-parallel-size-local 1)\n"
        )
        env = {
            "NUM_NODES": "8",
            "NUM_PREFILL_NODES": "2",
            "NUM_DECODE_NODES": "6",
            "ALL_NODES": " ".join(f"node{i}" for i in range(8)),
            "VLLM_PREFILL_ENGINES_PER_NODE": "1",
            "VLLM_DECODE_ENGINES_PER_NODE": "1",
            "VLLM_CONFIG": str(config),
            "SEGMENT": "4",
        }
        for rank in range(8):
            with self.subTest(rank=rank):
                status, stdout, stderr, recorded = self.run_independent_services(
                    mode="pd", rank=rank, engines_per_node=1, config_path=config, env_overrides=env
                )
                self.assertEqual(status, 7, stderr)
                engines = [args for key, args in recorded.items() if key.startswith("engine-")]
                self.assertEqual(len(engines), 1)
                [args] = engines
                self.assertEqual(args[args.index("--tensor-parallel-size") + 1], "4")
                self.assertEqual(args[args.index("--data-parallel-size") + 1], "1" if rank < 2 else "2")
                self.assertEqual(args[args.index("--data-parallel-size-local") + 1], "1")
                self.assertIn("--enable-expert-parallel", args)
                self.assertNotIn("--headless", args)
                if rank < 2:
                    self.assertNotIn("--data-parallel-start-rank", args)
                else:
                    head = f"node{2 + (rank - 2) // 2 * 2}"
                    self.assertEqual(args[args.index("--data-parallel-start-rank") + 1], str((rank - 2) % 2))
                    self.assertEqual(args[args.index("--data-parallel-address") + 1], head)
                    self.assertEqual(args[args.index("--data-parallel-rpc-port") + 1], "13346")
                    self.assertIn(f"Decode DP group head={head}", stdout)
                if rank == 0:
                    self.assert_router_arguments(
                        recorded["router"],
                        [f"http://node{i}:8001" for i in range(2)],
                        [f"http://node{i}:8001" for i in range(2, 8)],
                    )

        command, _, batch, calls = self.capture_submission(env=env)
        self.assertIn("--nodes=8", calls[0])
        self.assertIn("--segment=4", calls[0])
        start = 'read -r -a nodes <<< "$ALL_NODES"'
        setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
        path = Path(self.workdir) / "metrics.yaml"
        status, _, stderr = self.run_shell(setup, env=env | {"inference_metrics_config": str(path)})
        self.assertEqual(status, 0, stderr)
        urls = [f"http://node{i}:8001" for i in range(8)]
        self.assertEqual(
            yaml.safe_load(path.read_text())["inference_metrics"]["endpoints"],
            {f"node{i}": f"{url}/metrics" for i, url in enumerate(urls)},
        )
        setup = "cache_urls=()" + batch.split("cache_urls=()", 1)[1].split("    python3 -c", 1)[0]
        status, stdout, stderr = self.run_shell(
            'read -r -a nodes <<< "$ALL_NODES"\n' + setup + '\nprintf "%s\\n" "${cache_urls[@]}"', env=env
        )
        self.assertEqual(status, 0, stderr)
        self.assertEqual(stdout.splitlines(), urls)

    def test_decode_dp_group_argument_forms_and_local_ranks(self) -> None:
        config = Path(self.workdir) / "decode-dp.sh"
        for args in (
            "--data-parallel-size 8 --data-parallel-size-local 4",
            "--data-parallel-size=8 --data-parallel-size-local=4",
            "-dp 8 -dpl 4",
        ):
            with self.subTest(args=args):
                config.write_text(
                    f"VLLM_COMMON_ARGS=(--data-parallel-size 1)\nVLLM_PREFILL_ARGS=()\nVLLM_DECODE_ARGS=({args})\n"
                )
                status, _, stderr, recorded = self.run_independent_services(
                    mode="pd",
                    rank=7,
                    engines_per_node=1,
                    config_path=config,
                    env_overrides={
                        "NUM_NODES": "8",
                        "NUM_PREFILL_NODES": "2",
                        "NUM_DECODE_NODES": "6",
                        "ALL_NODES": " ".join(f"node{i}" for i in range(8)),
                    },
                )
                self.assertEqual(status, 7, stderr)
                [argv] = recorded.values()
                self.assertEqual(argv[argv.index("--data-parallel-start-rank") + 1], "4")
                self.assertEqual(argv[argv.index("--data-parallel-address") + 1], "node6")

    def test_nt4_bf16_prefill_group_with_four_decode_groups(self) -> None:
        """Execute every node's command: TP1/DP8 prefill and four separate TP1/DP8 decode groups."""
        recipe = yaml.safe_load((SCRIPT.parent / "build_container_configs/nemotron_4_super_bf16.yaml").read_text())
        config = SCRIPT.parent / "vllm_configs/nemotron_4_super_bf16.sh"
        env = {key: str(value) for key, value in recipe["shared_run_warmup_env_vars"].items()}
        env.update(
            VLLM_CONFIG=str(config),
            NUM_NODES="10",
            NUM_PREFILL_NODES="2",
            NUM_DECODE_NODES="8",
            ALL_NODES=" ".join(f"node{i}" for i in range(10)),
            SEGMENT="10",
        )
        self.assertEqual(env["VLLM_PD_DEPLOYMENT_MODE"], "independent")
        self.assertEqual(env["ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE"], "1")
        endpoints = [f"http://node{i}:8001" for i in range(10)]
        decode_groups: dict[str, list[int]] = {}
        for rank in range(10):
            with self.subTest(rank=rank):
                status, stdout, stderr, recorded = self.run_independent_services(
                    mode="pd", rank=rank, engines_per_node=1, config_path=config, env_overrides=env
                )
                self.assertEqual(status, 7, stderr)
                [argv] = [args for key, args in recorded.items() if key.startswith("engine-")]
                device, host, nixl_port, *args = argv

                def value(option: str) -> str:
                    return args[max(i for i, arg in enumerate(args) if arg == option) + 1]

                is_prefill = rank < 2
                head = f"node{rank // 2 * 2}"
                start_rank = rank % 2 * 4
                self.assertEqual(device, "GPU-d,GPU-b,GPU-a,GPU-c")
                self.assertEqual(host, f"node{rank}")
                self.assertEqual(nixl_port, "5600" if is_prefill else "5700")
                self.assertEqual(value("--tensor-parallel-size"), "1")
                self.assertEqual(value("--data-parallel-size"), "8")
                self.assertEqual(value("--data-parallel-size-local"), "4")
                self.assertEqual(value("--data-parallel-start-rank"), str(start_rank))
                self.assertEqual(value("--data-parallel-address"), head)
                self.assertEqual(value("--data-parallel-rpc-port"), "13345" if is_prefill else "13346")
                self.assertEqual(value("--host"), host)
                self.assertEqual(value("--port"), "8001")
                self.assertEqual(value("--dtype"), "bfloat16")
                self.assertEqual(value("--moe-backend"), "flashinfer_trtllm")
                self.assertIn("--enable-expert-parallel", args)
                self.assertNotIn("--headless", args)
                self.assertNotIn("--quantization", args)
                self.assertNotIn("--dwdp-config", args)
                transfer = json.loads(value("--kv-transfer-config"))
                self.assertEqual(transfer["kv_role"], "kv_producer" if is_prefill else "kv_consumer")
                self.assertIn(f"{'Prefill' if is_prefill else 'Decode'} DP group head={head}", stdout)
                if not is_prefill:
                    decode_groups.setdefault(head, []).extend(range(start_rank, start_rank + 4))
                if rank == 0:
                    self.assert_router_arguments(recorded["router"], endpoints[:2], endpoints[2:])
                else:
                    self.assertNotIn("router", recorded)
        self.assertEqual(decode_groups, {f"node{i}": list(range(8)) for i in (2, 4, 6, 8)})

        command, _, batch, calls = self.capture_submission(env=env)
        self.assertIn("--nodes=10", calls[0])
        self.assertIn("--segment=10", calls[0])
        # Hybrid DP exposes one API per node, so both nodes of every group are scraped and warmed.
        start = 'read -r -a nodes <<< "$ALL_NODES"'
        setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
        path = Path(self.workdir) / "metrics.yaml"
        status, _, stderr = self.run_shell(setup, env=env | {"inference_metrics_config": str(path)})
        self.assertEqual(status, 0, stderr)
        self.assertEqual(
            yaml.safe_load(path.read_text())["inference_metrics"]["endpoints"],
            {f"node{i}": f"{url}/metrics" for i, url in enumerate(endpoints)},
        )
        setup = "cache_urls=()" + batch.split("cache_urls=()", 1)[1].split("    python3 -c", 1)[0]
        status, stdout, stderr = self.run_shell(
            'read -r -a nodes <<< "$ALL_NODES"\n' + setup + '\nprintf "%s\\n" "${cache_urls[@]}"', env=env
        )
        self.assertEqual(status, 0, stderr)
        self.assertEqual(stdout.splitlines(), endpoints)

    def test_prefill_dp_group_argument_forms_and_local_ranks(self) -> None:
        config = Path(self.workdir) / "prefill-dp.sh"
        for args in (
            "--data-parallel-size 8 --data-parallel-size-local 4",
            "--data-parallel-size=8 --data-parallel-size-local=4",
            "-dp 8 -dpl 4",
        ):
            with self.subTest(args=args):
                config.write_text(
                    f"VLLM_COMMON_ARGS=(--data-parallel-size 1)\nVLLM_PREFILL_ARGS=({args})\nVLLM_DECODE_ARGS=()\n"
                )
                status, _, stderr, recorded = self.run_independent_services(
                    mode="pd",
                    rank=3,
                    engines_per_node=1,
                    config_path=config,
                    env_overrides={
                        "NUM_NODES": "8",
                        "NUM_PREFILL_NODES": "4",
                        "NUM_DECODE_NODES": "4",
                        "ALL_NODES": " ".join(f"node{i}" for i in range(8)),
                    },
                )
                self.assertEqual(status, 7, stderr)
                [argv] = recorded.values()
                self.assertEqual(argv[argv.index("--data-parallel-start-rank") + 1], "4")
                self.assertEqual(argv[argv.index("--data-parallel-address") + 1], "node2")
                self.assertEqual(argv[argv.index("--data-parallel-rpc-port") + 1], "13345")

    def test_prefill_dp_groups_reject_invalid_layouts_before_launch(self) -> None:
        config = Path(self.workdir) / "invalid-prefill-dp.sh"
        for args, overrides, error in (
            ("-dp 8 -dpl 4", {"NUM_PREFILL_NODES": "3"}, "NUM_PREFILL_NODES must be a multiple"),
            ("-dp 8 -dpl 4", {"ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE": "8"}, "vLLM balances local ranks"),
            ("-dp 3 -dpl 2", {}, "must be a multiple of data-parallel-size-local"),
            ("-dp 1 -dpl 2", {}, "must be a multiple of data-parallel-size-local"),
            ("-dp 8 -dpl 0", {}, "must be positive integers"),
            ("-dp 8 -dpl", {}, "must be positive integers"),
        ):
            with self.subTest(args=args, overrides=overrides):
                config.write_text(f"VLLM_COMMON_ARGS=()\nVLLM_PREFILL_ARGS=({args})\nVLLM_DECODE_ARGS=()\n")
                env = {"VLLM_CONFIG": str(config), "NUM_PREFILL_NODES": "2"} | overrides
                _, command = self.generate_commands(env=env)
                status, stdout, stderr = self.run_shell(
                    "vllm() { echo UNEXPECTED_LAUNCH; }; vllm-router() { echo UNEXPECTED_LAUNCH; };\n" + command,
                    env=env,
                )
                self.assertEqual(status, 1, stderr)
                self.assertIn(error, stderr)
                self.assertNotIn("UNEXPECTED_LAUNCH", stdout)

    def test_decode_dp_groups_reject_invalid_sizes(self) -> None:
        config = Path(self.workdir) / "invalid-decode-dp.sh"
        for args, error in (
            ("-dp 3 -dpl 2", "must be a multiple of data-parallel-size-local"),
            ("-dp 1 -dpl 2", "must be a multiple of data-parallel-size-local"),
            ("-dp 2 -dpl 0", "must be positive integers"),
            ("-dp 2 -dpl", "must be positive integers"),
        ):
            with self.subTest(args=args):
                config.write_text(f"VLLM_COMMON_ARGS=()\nVLLM_PREFILL_ARGS=()\nVLLM_DECODE_ARGS=({args})\n")
                env = {"VLLM_CONFIG": str(config), "NUM_DECODE_NODES": "6"}
                _, command = self.generate_commands(env=env)
                status, _, stderr = self.run_shell(command, env=env)
                self.assertEqual(status, 1, stderr)
                self.assertIn(error, stderr)

    def test_dwdp_prefill_and_dp_decode_launch(self) -> None:
        config = SCRIPT.parent / "vllm_configs/nemotron_3.5_super.sh"
        for rank in (0, 1):
            with self.subTest(rank=rank):
                status, _, stderr, recorded = self.run_independent_services(
                    mode="pd",
                    rank=rank,
                    engines_per_node=4 if rank == 0 else 1,
                    config_path=config,
                    env_overrides={
                        "VLLM_PREFILL_ENGINES_PER_NODE": "4",
                        "VLLM_DECODE_ENGINES_PER_NODE": "1",
                        "ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE": "1",
                    },
                )
                self.assertEqual(status, 7, stderr)
                engines = {key: args for key, args in recorded.items() if key.startswith("engine-")}
                self.assertEqual(len(engines), 4 if rank == 0 else 1)
                for index, gpu in enumerate(
                    ("GPU-d", "GPU-b", "GPU-a", "GPU-c") if rank == 0 else ("GPU-d,GPU-b,GPU-a,GPU-c",)
                ):
                    device, _, nixl_port, *args = engines[f"engine-{gpu}"]
                    self.assertEqual(device, gpu)
                    self.assertEqual(nixl_port, str((5600 if rank == 0 else 5700) + index))
                    self.assertEqual(args[args.index("--port") + 1], str(8001 + index))
                    self.assertEqual(args[args.index("--tensor-parallel-size") + 1], "1")
                    self.assertEqual(args[args.index("--data-parallel-size") + 1], "1" if rank == 0 else "4")
                    speculative = json.loads(args[args.index("--speculative-config") + 1])
                    expected_speculative = {"method": "mtp", "num_speculative_tokens": 5}
                    if rank == 0:
                        expected_speculative["num_speculative_tokens_per_batch_size"] = [[1, 1024, 0]]
                    self.assertEqual(speculative, expected_speculative)
                    self.assertIn("--use-replayssm", args)
                    self.assertEqual(args[args.index("--replayssm-buffer-len") + 1], "16")
                    self.assertEqual(args[args.index("--quantization") + 1], "nvfp4_per_token")
                    self.assertEqual(args[args.index("--kv-cache-dtype") + 1], "fp8")
                    self.assertNotIn("--enforce-eager", args)
                    compilation = json.loads(args[args.index("--compilation-config") + 1])
                    if rank == 0:
                        self.assertNotIn("--enable-expert-parallel", args)
                        self.assertEqual(compilation, {"mode": 3, "cudagraph_mode": "NONE"})
                        self.assertEqual(args[args.index("--moe-backend") + 1], "flashinfer_prims")
                        self.assertEqual(
                            json.loads(args[args.index("--dwdp-config") + 1]),
                            {
                                "rank": index,
                                "world_size": 4,
                                "port": 29590,
                                "timeout_seconds": 3600,
                                "merge_free": True,
                            },
                        )
                    else:
                        self.assertNotIn("--dwdp-config", args)
                        self.assertEqual(compilation["cudagraph_mode"], "FULL_DECODE_ONLY")
                        self.assertEqual(args[args.index("--max-cudagraph-capture-size") + 1], "1536")
                        self.assertIn("--enable-expert-parallel", args)
                        self.assertEqual(args[args.index("--moe-backend") + 1], "flashinfer_trtllm")
                if rank == 0:
                    self.assert_router_arguments(
                        recorded["router"],
                        [f"http://node0:{port}" for port in range(8001, 8005)],
                        ["http://node1:8001"],
                    )
                    router = recorded["router"]
                    self.assertEqual(router[router.index("--intra-node-data-parallel-size") + 1], "1")

    def test_asymmetric_pool_metrics_and_warmup_endpoints(self) -> None:
        env = {
            "VLLM_PREFILL_ENGINES_PER_NODE": "4",
            "VLLM_DECODE_ENGINES_PER_NODE": "1",
            "NUM_PREFILL_NODES": "2",
            "NUM_DECODE_NODES": "2",
            "ALL_NODES": "node0 node1 node2 node3",
            "SAVE_WARMED_CONTAINER": f"{self.workdir}/new.sqsh",
        }
        command, _, batch, _ = self.capture_submission(env=env)
        expected = [
            f"http://node{node}:{8001 + engine}" for node in range(4) for engine in range(4 if node < 2 else 1)
        ]
        start = 'read -r -a nodes <<< "$ALL_NODES"'
        setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
        path = Path(self.workdir) / "metrics.yaml"
        status, _, stderr = self.run_shell(setup, env=env | {"inference_metrics_config": str(path)})
        self.assertEqual(status, 0, stderr)
        self.assertEqual(
            yaml.safe_load(path.read_text())["inference_metrics"]["endpoints"],
            {f"node{i}": f"{url}/metrics" for i, url in enumerate(expected)},
        )
        setup = "cache_urls=()" + batch.split("cache_urls=()", 1)[1].split("    python3 -c", 1)[0]
        status, stdout, stderr = self.run_shell(
            "nodes=(node0 node1 node2 node3)\n" + setup + '\nprintf "%s\\n" "${cache_urls[@]}"', env=env
        )
        self.assertEqual(status, 0, stderr)
        self.assertEqual(stdout.splitlines(), expected)

    def test_independent_engine_and_router_exits_stop_all_peers(self) -> None:
        for engines_per_node in (2, 4):
            for role, exit_status in (
                ("engine-GPU-a,GPU-c" if engines_per_node == 2 else "engine-GPU-b", 0),
                ("router", 9),
                ("router", 0),
            ):
                with self.subTest(engines=engines_per_node, role=role, exit_status=exit_status):
                    status, stdout, stderr, recorded = self.run_independent_services(
                        engines_per_node=engines_per_node, mode="pd", exit_role=role, exit_status=exit_status
                    )
                    self.assertEqual(status, exit_status or 1, stderr)
                    for service in recorded:
                        if service != role:
                            self.assertIn(f"{service}-stopped", stdout)

    def test_independent_engine_shutdown_stops_all_services(self) -> None:
        for engines_per_node in (2, 4):
            status, stdout, stderr, recorded = self.run_independent_services(
                engines_per_node=engines_per_node, mode="pd", shutdown_signal="TERM"
            )
            self.assertEqual(status, 143, stderr)
            for service in recorded:
                self.assertIn(f"{service}-stopped", stdout)

    def test_multiple_engines_require_four_visible_gpus(self) -> None:
        for engines_per_node in (2, 4):
            for visible in ("0,1", ""):
                with self.subTest(engines=engines_per_node, visible=visible):
                    status, _, stderr, recorded = self.run_independent_services(
                        engines_per_node=engines_per_node, mode="pd", rank=1, visible_gpus=visible
                    )
                    self.assertEqual(status, 1, stderr)
                    self.assertIn("require at least four visible GPUs", stderr)
                    self.assertEqual(recorded, {})

    def test_independent_engine_profiling_uses_each_prefill_port_and_cleans_up(self) -> None:
        for engines_per_node in (2, 4):
            gpu_groups = (
                ("GPU-d,GPU-b", "GPU-a,GPU-c") if engines_per_node == 2 else ("GPU-d", "GPU-b", "GPU-a", "GPU-c")
            )
            for mode, rank in (("pd", 0), ("pd", 1), ("aggregated", 0)):
                with self.subTest(engines=engines_per_node, mode=mode, rank=rank):
                    status, stdout, stderr, recorded = self.run_independent_services(
                        engines_per_node=engines_per_node, mode=mode, rank=rank, profile=True
                    )
                    self.assertEqual(status, 7, stderr)
                    for index, gpu in enumerate(gpu_groups):
                        should_profile = mode == "pd" and rank == 0
                        self.assertEqual(f"profile-{gpu}" in recorded, should_profile)
                        self.assertEqual(f"trigger-{gpu}" in recorded, should_profile)
                        if should_profile:
                            port = 8001 + index
                            self.assertEqual(
                                recorded[f"trigger-{gpu}"],
                                [
                                    "http://node0:8000/health",
                                    f"http://node0:{port}/start_profile",
                                ],
                            )
                            args = recorded[f"profile-{gpu}"]
                            output = args[args.index("--output") + 1]
                            self.assertTrue(output.endswith(f"/prefill-12345-node0-port{port}-%p"))
                        if gpu != gpu_groups[1]:
                            self.assertIn(f"engine-{gpu}-stopped", stdout)

    def test_independent_engine_profile_shutdown_stops_servers(self) -> None:
        for engines_per_node in (2, 4):
            status, stdout, stderr, _ = self.run_independent_services(
                engines_per_node=engines_per_node, mode="pd", profile=True, shutdown_signal="TERM"
            )
            self.assertEqual(status, 143, stderr)
            for gpu in (
                ("GPU-d,GPU-b", "GPU-a,GPU-c") if engines_per_node == 2 else ("GPU-d", "GPU-b", "GPU-a", "GPU-c")
            ):
                self.assertIn(f"engine-{gpu}-stopped", stdout)
            self.assertIn("router-stopped", stdout)

    def test_independent_engine_metrics_include_every_engine(self) -> None:
        for engines_per_node in (2, 4):
            for mode in ("aggregated", "pd"):
                with self.subTest(engines=engines_per_node, mode=mode):
                    env = {
                        "VLLM_MODE": mode,
                        "VLLM_ENGINES_PER_NODE": str(engines_per_node),
                        "ALL_NODES": "node0 node1",
                    }
                    command, _ = self.generate_commands(env=env)
                    start = 'read -r -a nodes <<< "$ALL_NODES"'
                    setup = start + command.split(start, 1)[1].split("gym_config_args+=(--config", 1)[0]
                    path = Path(self.workdir) / "metrics.yaml"
                    status, _, stderr = self.run_shell(setup, env=env | {"inference_metrics_config": str(path)})
                    self.assertEqual(status, 0, stderr)
                    self.assertEqual(
                        yaml.safe_load(path.read_text())["inference_metrics"]["endpoints"],
                        {
                            f"node{node * engines_per_node + engine}": f"http://node{node}:{8001 + engine}/metrics"
                            for node in range(2)
                            for engine in range(engines_per_node)
                        },
                    )

    def test_multiple_engines_reject_incompatible_controls(self) -> None:
        for engines_per_node in (2, 4):
            for extra in ({"VLLM_PD_DEPLOYMENT_MODE": "coupled"}, {"ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE": "4"}):
                with self.subTest(engines=engines_per_node, extra=extra):
                    status, stdout, stderr = self.run_shell(
                        'sbatch() { printf "unexpected-submission\\n"; }; source "$@"',
                        str(SCRIPT),
                        env={"VLLM_ENGINES_PER_NODE": str(engines_per_node)} | extra,
                    )
                    self.assertEqual(status, 1, stderr)
                    self.assertNotIn("unexpected-submission", stdout)

    def test_tp1_shutdown_before_pid_registration_stops_all_services(self) -> None:
        for shutdown_signal, expected_status in (("TERM", 143), ("INT", 130)):
            with self.subTest(signal=shutdown_signal):
                status, stdout, stderr, recorded = self.run_independent_services(
                    mode="pd",
                    exit_role="none",
                    shutdown_signal=shutdown_signal,
                    shutdown_before_registration=True,
                )
                self.assertEqual(status, expected_status, stderr)
                self.assertEqual(set(recorded), {"router", *(f"engine-GPU-{gpu}" for gpu in "dbac")})
                for service in recorded:
                    self.assertIn(f"{service}-stopped", stdout)

    def test_generated_scripts_have_valid_syntax(self) -> None:
        """Parse the generated scripts too: outer bash -n cannot validate heredoc contents."""
        for env in (
            {},
            {"VLLM_PD_DEPLOYMENT_MODE": "coupled"},
            {"VLLM_MODE": "aggregated"},
            {"VLLM_ENGINES_PER_NODE": "2"},
            {"VLLM_MODE": "aggregated", "VLLM_ENGINES_PER_NODE": "2"},
            {"VLLM_ENGINES_PER_NODE": "4"},
            {"VLLM_MODE": "aggregated", "VLLM_ENGINES_PER_NODE": "4"},
        ):
            with self.subTest(env=env):
                evaluation, serving, batch, _ = self.capture_submission("--config", "benchmark.yaml", env=env)
                for name, command in (("evaluation", evaluation), ("serving", serving), ("batch", batch)):
                    with self.subTest(script=name):
                        if name == "batch":
                            self.require_batch_bash()
                        result = subprocess.run([BASH, "-n"], input=command, text=True, capture_output=True, timeout=5)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_warmed_container_scripts_have_valid_syntax(self) -> None:
        for mode in ({}, {"VLLM_PD_DEPLOYMENT_MODE": "coupled"}, {"VLLM_MODE": "aggregated"}):
            with self.subTest(mode=mode):
                evaluation, serving, batch, submissions = self.capture_submission(
                    env=mode | {"SAVE_WARMED_CONTAINER": f"{self.workdir}/warmed.sqsh"}
                )
                self.assertEqual(len(submissions), 1)
                for name, command in (("evaluation", evaluation), ("serving", serving), ("batch", batch)):
                    with self.subTest(script=name):
                        if name == "batch":
                            self.require_batch_bash()
                        result = subprocess.run([BASH, "-n"], input=command, text=True, capture_output=True, timeout=5)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_warmed_container_uses_image_local_caches(self) -> None:
        for mode in ("warmup", "baked", "legacy", "disabled"):
            with self.subTest(mode=mode):
                root = Path(self.workdir) / mode
                cache = root / "flashinfer-autotune-cache"
                cache.mkdir(parents=True)
                if mode != "warmup":
                    (cache / ".baked").touch()
                if mode in ("baked", "disabled"):
                    (cache / ".startup-plans-baked").touch()
                _, serving, _, _ = self.capture_submission(
                    env={"SAVE_WARMED_CONTAINER": f"{root}/warmed.sqsh"} if mode == "warmup" else {}
                )
                setup = "baked_cache=" + serving.split("baked_cache=", 1)[1].split("# Custom images", 1)[0]
                setup = setup.replace("/opt", str(root))
                inspect = r"""
printf '%s\n' "${VLLM_CACHE_ROOT-unset}" "${VLLM_ENABLE_STARTUP_PLAN-unset}" "${FLASHINFER_WORKSPACE_BASE-unset}"
"""
                status, stdout, stderr = self.run_shell(
                    setup + inspect, env={"VLLM_ENABLE_STARTUP_PLAN": "0"} if mode == "disabled" else {}
                )
                self.assertEqual(status, 0, stderr)
                self.assertEqual(
                    stdout.splitlines()[-3:],
                    [
                        "unset" if mode == "legacy" else str(root / "vllm-cache"),
                        "unset" if mode == "legacy" else "0" if mode == "disabled" else "1",
                        str(root / "flashinfer-warmup-workspace") if mode == "warmup" else "unset",
                    ],
                )
                self.assertEqual((cache / ".warmup-start").exists(), mode == "warmup")

    def test_ultra_runtime_settings_preserve_launcher_network_defaults(self) -> None:
        """Ultra sets its model runner and state layout while inheriting the network defaults."""
        expected = {
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
            "UCX_TLS": "rc_x,rc,dc_x,dc,cuda_copy,cuda_ipc",
            "UCX_RNDV_SCHEME": "get_zcopy",
            "UCX_RNDV_THRESH": "0",
            "UCX_NET_DEVICES": "mlx5_0,mlx5_1,mlx5_3,mlx5_4",
            "UCX_IB_ADDR_TYPE": "unset",
            "NCCL_CUMEM_ENABLE": "1",
            "NCCL_MNNVL_ENABLE": "1",
            "NCCL_NVLS_ENABLE": "1",
        }
        recipe = str(SCRIPT.parent / "vllm_configs/nemotron_3_ultra.sh")
        _, command = self.generate_commands(env={"VLLM_CONFIG": recipe})
        setup = command.split("this_node_hostname=", 1)[0]
        inspect = '\nfor name in "$@"; do printf "%s\\0" "${!name-unset}"; done\n'
        status, stdout, stderr = self.run_shell(setup + inspect, *expected)
        self.assertEqual(status, 0, stderr)
        self.assertEqual(dict(zip(expected, stdout.removesuffix("\0").split("\0"), strict=True)), expected)

    def test_cluster_network_overrides_reach_worker_processes(self) -> None:
        """Run the generated startup and verify exported overrides, including disabled switches."""
        overrides = {
            "UCX_TLS": "rc,cuda_copy,cuda_ipc",
            "UCX_RNDV_SCHEME": "auto",
            "UCX_RNDV_THRESH": "8192",
            "UCX_NET_DEVICES": "mlx5_7:1,mlx5_8:1",
            "NCCL_CUMEM_ENABLE": "0",
            "NCCL_MNNVL_ENABLE": "0",
            "NCCL_NVLS_ENABLE": "0",
            "NCCL_IB_HCA": "=rdma_vf_rail0,rdma_vf_rail1,rdma_vf_rail2,rdma_vf_rail3",
            "NCCL_IB_ADDR_FAMILY": "AF_INET6",
            "NCCL_IB_TIMEOUT": "20",
            "NCCL_SOCKET_IFNAME": "eth0",
            "NCCL_IB_ADAPTIVE_ROUTING": "1",
            "NCCL_DEBUG": "WARN",
            "NCCL_NET_PLUGIN": "spcx",
            "GLOO_SOCKET_IFNAME": "eth1",
        }
        for devices in ("mlx5_7:1,mlx5_8:1", "all"):
            with self.subTest(devices=devices):
                overrides["UCX_NET_DEVICES"] = devices
                _, command = self.generate_commands(env=overrides)
                setup = command.split("this_node_hostname=", 1)[0]
                inspect = '\nfor name in "$@"; do printenv "$name"; done\n'
                status, stdout, stderr = self.run_shell(setup + inspect, *overrides, env=overrides)
                self.assertEqual(status, 0, stderr)
                self.assertEqual(dict(zip(overrides, stdout.splitlines(), strict=True)), overrides)

    def test_prefill_profile_wraps_only_prefill_workers(self) -> None:
        recipe = str(SCRIPT.parent / "vllm_configs/nemotron_3.5_super.sh")
        # Record the actual Nsight invocation, then pass through to the serving stub.
        profiler_stub = r"""
nsys() {
    printf '%s\0' "$VLLM_WORKER_MULTIPROC_METHOD" "$@" > "$TEST_NSYS_ARGS"
    while [[ "$1" != vllm ]]; do shift; done
    "$@"
}
"""
        capture = Path(self.workdir) / "nsys_args"
        profile_dir = Path(self.workdir) / "profile with spaces"
        for mode in ("independent", "coupled", "aggregated"):
            for enabled in ("0", "1"):
                env = {
                    "VLLM_CONFIG": recipe,
                    "VLLM_MODE": "aggregated" if mode == "aggregated" else "pd",
                    "VLLM_PD_DEPLOYMENT_MODE": "coupled" if mode == "coupled" else "independent",
                    "PROFILE_PREFILL": enabled,
                    "PREFILL_PROFILE_STEPS": "7",
                    "PREFILL_PROFILE_DELAY_SECONDS": "manual",
                    "PREFILL_PROFILE_DIR": str(profile_dir),
                    "TEST_NSYS_ARGS": str(capture),
                }
                _, command = self.generate_commands(env=env)
                for rank in (0, 1, 4, 5):
                    with self.subTest(mode=mode, enabled=enabled, rank=rank):
                        if mode == "aggregated":
                            # Empty-array expansion under nounset needs a newer Bash than macOS 3.2.
                            self.require_batch_bash()
                        capture.unlink(missing_ok=True)
                        _, _, args, _ = self.serving_arguments(
                            profiler_stub + command,
                            rank=rank,
                            coupled_head=mode == "coupled" and rank == 0,
                            env=env,
                        )
                        should_profile = enabled == "1" and rank < 4 and mode != "aggregated"
                        self.assertEqual(capture.exists(), should_profile)
                        self.assertEqual("--profiler-config" in args, should_profile)
                        if should_profile:
                            profiler_args = capture.read_text().removesuffix("\0").split("\0")
                            self.assertEqual(profiler_args[:2], ["spawn", "profile"])
                            self.assertIn("--capture-range=cudaProfilerApi", profiler_args)
                            self.assertIn("--capture-range-end=stop", profiler_args)
                            self.assertIn("--cuda-graph-trace=node", profiler_args)
                            for flag in (
                                "--trace=cuda,nvtx,osrt,nccl,cublas,cublas-verbose",
                                "--nccl-trace=all",
                                "--pytorch=functions-trace-shapes",
                                "--sample=process-tree",
                                "--cudabacktrace=all",
                                "--python-backtrace=cuda",
                                "--python-sampling=true",
                            ):
                                self.assertIn(flag, profiler_args)
                            output = profiler_args[profiler_args.index("--output") + 1]
                            self.assertEqual(output, str(profile_dir / f"prefill-12345-node{rank}-port8001-%p"))
                            self.assertTrue(profile_dir.is_dir())
                            config = json.loads(args[args.index("--profiler-config") + 1])
                            self.assertEqual(config, {"profiler": "cuda", "max_iterations": 7})

    def test_prefill_profile_automatically_waits_for_router_and_warmup(self) -> None:
        _, command = self.generate_commands()
        setup = command.split('\nmooncake_pid=""', 1)[0]
        stubs = r"""
hostname() { echo node1; }
curl() {
    if [[ "${*: -1}" == http://node0:8000/health ]]; then
        echo router-health
        if [[ ! -f router-ready ]]; then touch router-ready; return 22; fi
    else
        [[ "${*: -3}" == '-X POST http://node1:8001/start_profile' ]] || return 99
        echo post
        return "${TEST_POST_STATUS:-0}"
    fi >> events
}
sleep() { echo sleep >> events; SECONDS=$((SECONDS + 1)); }
"""
        for post_status in ("0", "22"):
            with self.subTest(post_status=post_status):
                for name in ("router-ready", "events"):
                    (Path(self.workdir) / name).unlink(missing_ok=True)
                status, _, stderr = self.run_shell(
                    stubs
                    + setup
                    + "\nrole=prefill\nmin_running=\nprofile_delay=2\nprofile_port=8001\nsteps=20\ntrigger_profile\n",
                    env={"TEST_POST_STATUS": post_status},
                )
                self.assertEqual(status, 0 if post_status == "0" else 1, stderr)
                self.assertEqual(
                    (Path(self.workdir) / "events").read_text().splitlines(),
                    ["router-health", "sleep", "router-health", "sleep", "sleep", "post"],
                )
                self.assertIn("capture started" if post_status == "0" else "Could not start", stderr)

    def test_prefill_profile_readiness_timeout_does_not_start_capture(self) -> None:
        _, command = self.generate_commands(env={"ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS": "2"})
        setup = command.split('\nmooncake_pid=""', 1)[0]
        stubs = r"""
hostname() { echo node1; }
curl() {
    local url="${*: -1}"
    echo "$url" >> urls
    return 22
}
sleep() { SECONDS=$((SECONDS + 1)); }
"""
        status, _, stderr = self.run_shell(
            stubs
            + setup
            + "\nrole=prefill\nmin_running=\nprofile_delay=0\nprofile_port=8001\nsteps=20\ntrigger_profile\n",
        )
        self.assertEqual(status, 1, stderr)
        self.assertIn("Timed out waiting for http://node0:8000/health", stderr)
        self.assertNotIn("capturing in", stderr)
        self.assertEqual(
            (Path(self.workdir) / "urls").read_text().splitlines(),
            ["http://node0:8000/health"] * 3,
        )

    def test_prefill_profile_autotrigger_only_runs_on_api_workers(self) -> None:
        _, command = self.generate_commands()
        setup = command.split('\nmooncake_pid=""', 1)[0]
        stubs = r"""
nsys() {
    if [[ " $* " == *' --headless '* || "$PREFILL_PROFILE_DELAY_SECONDS" == manual ]]; then return; fi
    while [[ ! -f posted ]]; do "$TEST_SLEEP" 0.01; done
}
curl() {
    echo "${*: -1}" >> urls
    if [[ "${*: -1}" == */start_profile ]]; then touch posted; fi
}
"""
        for delay, headless in (("0", False), ("0", True), ("manual", False)):
            with self.subTest(delay=delay, headless=headless):
                for name in ("posted", "urls"):
                    (Path(self.workdir) / name).unlink(missing_ok=True)
                status, _, stderr = self.run_shell(
                    stubs + setup + '\nserve_prefill 8001 /test/model "$@"\n',
                    *(["--headless"] if headless else []),
                    env={"PROFILE_PREFILL": "1", "PREFILL_PROFILE_DELAY_SECONDS": delay},
                )
                self.assertEqual(status, 0, stderr)
                urls = Path(self.workdir) / "urls"
                self.assertEqual(urls.exists(), delay == "0" and not headless)
                if urls.exists():
                    self.assertEqual(
                        [url.rsplit("/", 1)[1] for url in urls.read_text().splitlines()],
                        ["health", "start_profile"],
                    )

    def test_prefill_profile_rejects_invalid_steps_or_missing_nsys(self) -> None:
        _, command = self.generate_commands()
        setup = command.split('\nmooncake_pid=""', 1)[0]
        # Hide nsys regardless of what is installed on the test host.
        stubs = r"""
command() { if [[ "$*" == '-v nsys' ]]; then return 1; else builtin command "$@"; fi; }
id() { echo 1000; }
vllm() { echo 'unexpected server launch'; }
"""
        for steps, expected in (
            ("0", "must be a positive integer"),
            ("-1", "must be a positive integer"),
            ("1.5", "must be a positive integer"),
            ("abc", "must be a positive integer"),
            ("20", "Installing Nsight Systems requires root"),
        ):
            with self.subTest(steps=steps):
                status, stdout, stderr = self.run_shell(
                    stubs + setup + "\nserve_prefill 8001 /test/model\n",
                    env={"PROFILE_PREFILL": "1", "PREFILL_PROFILE_STEPS": steps},
                )
                self.assertNotEqual(status, 0)
                self.assertNotIn("unexpected server launch", stdout)
                self.assertIn(expected, stderr)

    def test_prefill_profile_installs_nsys_for_container_architecture(self) -> None:
        _, command = self.generate_commands()
        setup = command.split('\nmooncake_pid=""', 1)[0]
        # Stub every system mutation: installation must never touch the test host.
        stubs = r"""
command() {
    if [[ "$*" == '-v nsys' ]]; then [[ -f installed ]]; else builtin command "$@"; fi
}
source() {
    if [[ "$1" == /etc/os-release ]]; then ID=ubuntu; VERSION_ID=24.04; else builtin source "$@"; fi
}
id() { echo 0; }
dpkg() { echo "$TEST_ARCH"; }
apt-get() {
    echo "$*" >> apt_calls
    if [[ "$TEST_FAILURE" == apt ]]; then return 42; fi
    if [[ " $* " == *' nsight-systems-cli '* && "$TEST_FAILURE" != missing ]]; then touch installed; fi
}
mkdir() { [[ "$*" == '-p /usr/share/keyrings' ]]; }
wget() { echo public-key; }
gpg() { cat > key; [[ "$TEST_FAILURE" != key ]]; }
tee() { cat > repository; }
nsys() { echo "$*" >> nsys_calls; }
"""
        for arch, failure in (
            ("arm64", "none"),
            ("amd64", "none"),
            ("arm64", "apt"),
            ("arm64", "key"),
            ("arm64", "missing"),
        ):
            with self.subTest(arch=arch, failure=failure):
                for name in ("installed", "apt_calls", "repository", "key", "nsys_calls"):
                    (Path(self.workdir) / name).unlink(missing_ok=True)
                status, _, stderr = self.run_shell(
                    stubs + setup + "\nensure_nsys\nensure_nsys\n",
                    env={"TEST_ARCH": arch, "TEST_FAILURE": failure},
                )
                apt_calls = (Path(self.workdir) / "apt_calls").read_text().splitlines()
                if failure == "none":
                    self.assertEqual(status, 0, stderr)
                    self.assertEqual(
                        apt_calls,
                        [
                            "update",
                            "install -y --no-install-recommends wget gnupg ca-certificates",
                            "update",
                            "install -y --no-install-recommends nsight-systems-cli curl",
                        ],
                    )
                    self.assertEqual(
                        (Path(self.workdir) / "repository").read_text(),
                        "deb [signed-by=/usr/share/keyrings/nvidia-devtools-keyring.gpg] "
                        f"https://developer.download.nvidia.com/devtools/repos/ubuntu2404/{arch}/ /\n",
                    )
                    self.assertEqual((Path(self.workdir) / "nsys_calls").read_text(), "--version\n")
                else:
                    self.assertNotEqual(status, 0)
                    self.assertFalse((Path(self.workdir) / "nsys_calls").exists())
                    self.assertIn("installation completed" if failure == "missing" else "installation failed", stderr)
                    self.assertEqual(len(apt_calls), {"apt": 1, "key": 2, "missing": 4}[failure])

    def test_prefill_profile_cancels_pending_trigger_when_server_exits(self) -> None:
        _, command = self.generate_commands()
        setup = command.split('\nmooncake_pid=""', 1)[0]
        stubs = r"""
nsys() {
    while [[ ! -f trigger_started ]]; do "$TEST_SLEEP" 0.01; done
    return 17
}
trigger_profile() {
    trap 'touch trigger_stopped; exit 0' TERM
    touch trigger_started
    while true; do "$TEST_SLEEP" 0.01; done
}
"""
        status, _, stderr = self.run_shell(
            setup + stubs + "\nserve_prefill 8001 /test/model\n",
            env={"PROFILE_PREFILL": "1"},
        )
        self.assertEqual(status, 17, stderr)
        self.assertTrue((Path(self.workdir) / "trigger_stopped").exists())

    def test_api_server_count_is_removed_only_from_headless_ranks(self):
        with TemporaryDirectory(prefix="gym-headless-args-") as directory:
            config = Path(directory) / "config with spaces.sh"
            config.write_text(
                "VLLM_COMMON_ARGS=(--api-server-count 3 --common-test 'value with spaces')\n"
                "VLLM_PREFILL_ARGS=(--prefill-test producer --api-server-count=2)\n"
                "VLLM_DECODE_ARGS=(--api-server-count 5 --decode-test consumer)\n"
            )
            for mode, ranks in (("coupled", (1, 3, 4, 5, 7)), ("independent", (1,))):
                env = {"VLLM_PD_DEPLOYMENT_MODE": mode, "VLLM_CONFIG": str(config)}
                _, command = self.generate_commands(env=env)
                for rank in ranks:
                    with self.subTest(mode=mode, rank=rank):
                        _, _, args, _ = self.serving_arguments(command, rank=rank, env=env)
                        self.assertIn("value with spaces", args)
                        self.assertIn("producer" if rank < 4 else "consumer", args)
                        if mode == "coupled" and rank != 4:
                            self.assertIn("--headless", args)
                            self.assertFalse(any(arg.startswith("--api-server-count") for arg in args))
                            self.assertEqual(
                                args[: args.index("--headless")],
                                [
                                    "serve",
                                    "/test/model",
                                    "--served-model-name",
                                    "/test/model",
                                    "--common-test",
                                    "value with spaces",
                                    "--prefill-test" if rank < 4 else "--decode-test",
                                    "producer" if rank < 4 else "consumer",
                                ],
                            )
                        else:
                            self.assertNotIn("--headless", args)
                            self.assertIn("--api-server-count", args)
                            self.assertIn("3", args)
                            if mode == "coupled":
                                self.assertEqual(args[-2:], ["--api-server-count", "1"])
                            else:
                                self.assertIn("--api-server-count=2", args)

    def test_multinode_aggregated_headless_ranks_drop_api_server_count(self) -> None:
        """Model configs set --api-server-count for the serving rank; the headless ranks of one engine reject it."""
        with TemporaryDirectory(prefix="gym-aggregated-headless-") as directory:
            config = Path(directory) / "config with spaces.sh"
            config.write_text(
                "VLLM_COMMON_ARGS=(--api-server-count 3 --common-test 'value with spaces')\n"
                "VLLM_PREFILL_ARGS=(--prefill-test producer --api-server-count=2)\n"
            )
            env = self.MULTINODE_ENV | {"VLLM_CONFIG": str(config)}
            _, command = self.generate_commands(env=env)
            for rank in (1, 3):  # rank 0 serves the API and keeps its tuning
                with self.subTest(rank=rank):
                    _, _, args, _ = self.serving_arguments(
                        command, rank=rank, env=env, extra_stubs='getent() { echo "127.0.0.1 STREAM node0"; }\n'
                    )
                    self.assertIn("--headless", args)
                    self.assertIn("value with spaces", args)
                    self.assertIn("producer", args)
                    self.assertFalse(any(arg.startswith("--api-server-count") for arg in args), args)

    def test_coupled_nodes_use_correct_tier_roles_and_ranks(self) -> None:
        """Assign coupled tier roles, ranks, and ports while leaving router balancing thresholds at defaults."""
        for prefill_count, decode_count in ((1, 1), (1, 4), (2, 3), (4, 4)):
            env = {
                "VLLM_PD_DEPLOYMENT_MODE": "coupled",
                "NUM_PREFILL_NODES": str(prefill_count),
                "NUM_DECODE_NODES": str(decode_count),
                "MODEL_NAME": "served-model-alias",
            }
            _, command = self.generate_commands(env=env)
            for rank in range(prefill_count + decode_count):
                with self.subTest(prefill=prefill_count, decode=decode_count, rank=rank):
                    host, nixl_port, args, router = self.serving_arguments(
                        command, rank=rank, coupled_head=rank == 0, env=env
                    )
                    is_prefill = rank < prefill_count
                    local_rank = rank if is_prefill else rank - prefill_count
                    head = "node0" if is_prefill else f"node{prefill_count}"
                    self.assertEqual(host, f"node{rank}")
                    self.assertEqual(nixl_port, "5600" if is_prefill else "5700")
                    expected = [
                        "serve",
                        "/test/model",
                        "--served-model-name",
                        "served-model-alias",
                        "--common-test",
                        "value with spaces",
                        "--prefill-test" if is_prefill else "--decode-test",
                        "producer" if is_prefill else "consumer",
                    ]
                    if local_rank == 0:
                        expected += ["--host", host, "--port", "8001"]
                    else:
                        expected += ["--headless"]
                    expected += ["--data-parallel-size", str(prefill_count if is_prefill else decode_count)]
                    expected += ["--data-parallel-size-local", "1"]
                    if local_rank != 0:
                        expected += ["--data-parallel-start-rank", str(local_rank)]
                    expected += [
                        "--data-parallel-address",
                        head,
                        "--data-parallel-rpc-port",
                        "13345" if is_prefill else "13346",
                    ]
                    if local_rank == 0:
                        expected += ["--api-server-count", "1"]
                    self.assertEqual(args, expected)
                    if rank == 0:
                        self.assert_router_arguments(
                            router, ["http://node0:8001"], [f"http://node{prefill_count}:8001"]
                        )
                    else:
                        self.assertEqual(router, [])

    def test_nt4_dwdp_prefill_with_dp8_decode(self) -> None:
        """The canonical recipe launches eight DWDP prefill APIs and two DP8 decode APIs."""
        config = SCRIPT.parent / "vllm_configs/nemotron_4_super.sh"
        env = {
            "VLLM_CONFIG": str(config),
            "VLLM_PD_DEPLOYMENT_MODE": "independent",
            "NUM_NODES": "4",
            "NUM_PREFILL_NODES": "2",
            "NUM_DECODE_NODES": "2",
            "ALL_NODES": "node0 node1 node2 node3",
            "VLLM_PREFILL_ENGINES_PER_NODE": "4",
            "VLLM_DECODE_ENGINES_PER_NODE": "1",
            "ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE": "1",
        }
        for rank in range(4):
            with self.subTest(rank=rank):
                status, _, stderr, recorded = self.run_independent_services(
                    mode="pd",
                    rank=rank,
                    engines_per_node=4 if rank < 2 else 1,
                    config_path=config,
                    env_overrides=env,
                )
                self.assertEqual(status, 7, stderr)
                engines = [args for key, args in sorted(recorded.items()) if key.startswith("engine-")]
                self.assertEqual(len(engines), 4 if rank < 2 else 1)
                dwdp_ranks = set()
                for args in engines:

                    def value(option: str) -> str:
                        return args[max(i for i, arg in enumerate(args) if arg == option) + 1]

                    self.assertEqual(value("--tensor-parallel-size"), "1")
                    self.assertEqual(value("--data-parallel-size"), "1" if rank < 2 else "8")
                    self.assertEqual(value("--data-parallel-size-local"), "1" if rank < 2 else "4")
                    self.assertNotIn("--headless", args)
                    self.assertEqual(value("--gpu-memory-utilization"), "0.92")
                    self.assertEqual(value("--prefix-cache-retention-interval"), "0")
                    self.assertEqual(value("--quantization"), "nvfp4_per_token")
                    self.assertEqual(value("--dtype"), "bfloat16")
                    self.assertEqual(value("--kv-cache-dtype"), "fp8")
                    self.assertEqual(value("--max-num-seqs"), "256")
                    self.assertIn("--use-replayssm", args)
                    self.assertEqual(value("--mamba-backend"), "flashinfer")
                    self.assertEqual(value("--replayssm-buffer-len"), "16")
                    speculation = json.loads(value("--speculative-config"))
                    self.assertEqual(speculation["num_speculative_tokens"], 7)
                    graphs = json.loads(value("--compilation-config"))
                    if rank < 2:
                        self.assertNotIn("--enable-expert-parallel", args)
                        self.assertNotIn("--data-parallel-start-rank", args)
                        dwdp = json.loads(value("--dwdp-config"))
                        dwdp_ranks.add(dwdp.pop("rank"))
                        self.assertEqual(
                            dwdp,
                            {
                                "world_size": 4,
                                "port": 29590,
                                "timeout_seconds": 3600,
                                "merge_free": True,
                            },
                        )
                        self.assertEqual(value("--moe-backend"), "flashinfer_prims")
                        self.assertEqual(speculation["num_speculative_tokens_per_batch_size"], [[1, 1024, 0]])
                        self.assertEqual(graphs["cudagraph_mode"], "NONE")
                        self.assertEqual(value("--max-num-batched-tokens"), "16384")
                    else:
                        self.assertEqual(value("--data-parallel-address"), "node2")
                        self.assertEqual(value("--data-parallel-start-rank"), str((rank - 2) * 4))
                        self.assertIn("--enable-expert-parallel", args)
                        self.assertNotIn("--dwdp-config", args)
                        self.assertEqual(value("--moe-backend"), "flashinfer_trtllm")
                        self.assertNotIn("num_speculative_tokens_per_batch_size", speculation)
                        self.assertEqual(graphs["cudagraph_mode"], "FULL_DECODE_ONLY")
                        self.assertEqual(max(graphs["cudagraph_capture_sizes"]), 2048)
                        self.assertTrue(all(size % 8 == 0 for size in graphs["cudagraph_capture_sizes"]))
                        self.assertEqual(value("--max-cudagraph-capture-size"), "2048")
                        self.assertEqual(value("--max-num-batched-tokens"), "2048")
                    transfer = json.loads(value("--kv-transfer-config"))
                    connectors = transfer["kv_connector_extra_config"]["connectors"]
                    self.assertEqual(
                        [c["kv_connector"] for c in connectors], ["NixlConnector", "MooncakeStoreConnector"]
                    )
                    self.assertEqual(transfer["kv_role"], "kv_producer" if rank < 2 else "kv_consumer")
                if rank < 2:
                    self.assertEqual(dwdp_ranks, {0, 1, 2, 3})
                if rank == 0:
                    self.assert_router_arguments(
                        recorded["router"],
                        [f"http://node{node}:{port}" for node in (0, 1) for port in range(8001, 8005)],
                        ["http://node2:8001", "http://node3:8001"],
                    )

    def test_coupled_local_dp_size_uses_each_role_override(self) -> None:
        with TemporaryDirectory(prefix="gym-coupled-dp-") as directory:
            config = Path(directory) / "config.sh"
            config.write_text(
                "VLLM_COMMON_ARGS=(--data-parallel-size-local 1)\n"
                "VLLM_PREFILL_ARGS=(--data-parallel-size-local=4)\n"
                "VLLM_DECODE_ARGS=(-dpl 2)\n"
            )
            env = {"VLLM_CONFIG": str(config), "VLLM_PD_DEPLOYMENT_MODE": "coupled"}
            _, command = self.generate_commands(env=env)
            for rank, size, local, start in ((1, 16, 4, 4), (3, 16, 4, 12), (5, 8, 2, 2), (7, 8, 2, 6)):
                with self.subTest(rank=rank):
                    _, _, args, _ = self.serving_arguments(command, rank=rank, env=env)
                    self.assertIn("--headless", args)
                    # These are appended after model args, so inspect the final values.
                    for option, expected in (
                        ("--data-parallel-size", size),
                        ("--data-parallel-size-local", local),
                        ("--data-parallel-start-rank", start),
                    ):
                        index = max(i for i, arg in enumerate(args) if arg == option)
                        self.assertEqual(args[index + 1], str(expected))

    def test_coupled_invalid_local_dp_size_stops_before_launch(self) -> None:
        with TemporaryDirectory(prefix="gym-coupled-dp-invalid-") as directory:
            config = Path(directory) / "config.sh"
            env = {"VLLM_CONFIG": str(config), "VLLM_PD_DEPLOYMENT_MODE": "coupled"}
            for option in ("--data-parallel-size-local", "--data-parallel-size-local 0", "-dpl=-1", "-dpl=abc"):
                with self.subTest(option=option):
                    config.write_text(f"VLLM_COMMON_ARGS=()\nVLLM_PREFILL_ARGS=({option})\n")
                    _, command = self.generate_commands(env=env)
                    status, stdout, stderr = self.run_shell(
                        "vllm() { echo UNEXPECTED_LAUNCH; }; vllm-router() { echo UNEXPECTED_LAUNCH; };\n" + command,
                        env=env,
                    )
                    self.assertEqual(status, 1, stderr)
                    self.assertIn("Coupled data-parallel-size-local must be a positive integer", stderr)
                    self.assertNotIn("UNEXPECTED_LAUNCH", stdout)

    def test_router_overrides_apply_to_both_deployment_modes(self):
        """Apply router policy and local data-parallel overrides in both deployment modes."""
        for mode in ("independent", "coupled"):
            with self.subTest(mode=mode):
                env = {
                    "VLLM_PD_DEPLOYMENT_MODE": mode,
                    "ROUTER_PREFILL_POLICY": "round_robin",
                    "ROUTER_DECODE_POLICY": "random",
                    "ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE": "2",
                    "ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS": "2400",
                }
                _, command = self.generate_commands(env=env)
                _, _, _, router = self.serving_arguments(command, rank=0, coupled_head=mode == "coupled", env=env)
                for flag, value in (
                    ("--prefill-policy", "round_robin"),
                    ("--decode-policy", "random"),
                    ("--intra-node-data-parallel-size", "2"),
                    ("--worker-startup-timeout-secs", "2400"),
                ):
                    self.assertEqual(router.count(flag), 1)
                    self.assertEqual(router[router.index(flag) + 1], value)
                self.assertEqual(
                    self.settings(self.eval_arguments(env=env), "model_endpoint_readiness_timeout_seconds"),
                    ["++model_endpoint_readiness_timeout_seconds=2400"],
                )

    def test_independent_router_startup_failure_stops_launch(self) -> None:
        """Stop independent startup when the router exits during main's five-second startup check."""
        stubs = r"""
VLLM_COMMON_ARGS=(--common-test common)
VLLM_PREFILL_ARGS=(--prefill-test producer)
VLLM_DECODE_ARGS=()
vllm-router() { return "$TEST_ROUTER_STATUS"; }
vllm() { printf 'unexpected-vllm-start\n'; }
hostname() { printf 'node0\n'; }
# Reap the failed router deterministically instead of waiting five real seconds.
sleep() { printf 'startup-delay=%s\n' "$1"; wait "$router_pid" || true; }
"""
        _, command = self.generate_commands()
        for router_status in (0, 7):
            with self.subTest(router_status=router_status):
                status, stdout, stderr = self.run_shell(
                    stubs + command, env={"TEST_ROUTER_STATUS": str(router_status)}
                )
                self.assertEqual(status, 1, stderr)
                self.assertEqual(stdout, "startup-delay=5\n")
                self.assertIn("vllm-router exited during startup", stderr)

    def test_existing_recipes_preserve_sampling_overrides(self):
        """Pass through existing models' sampling parameters without injecting Ultra evaluation defaults."""
        for name in ("inkling_small.sh", "qwen3.5-122b-a10b.sh", "nemotron_3.5_super.sh", "nemotron_3.5_lightning.sh"):
            with self.subTest(recipe=name):
                args = self.eval_arguments(env={"VLLM_CONFIG": str(SCRIPT.parent / "vllm_configs" / name)})
                expected = (
                    []
                    if name == "inkling_small.sh"
                    else [
                        "++policy_model.responses_api_models.vllm_model.sampling_overrides.temperature=1.0",
                        "++policy_model.responses_api_models.vllm_model.sampling_overrides.top_p=0.95",
                    ]
                )
                self.assertEqual([arg for arg in args if ".sampling_overrides." in arg], expected)
                self.assertEqual(self.settings(args, "num_samples_in_parallel"), [])
                self.assertEqual(self.settings(args, "resume_from_cache"), [])

    def test_submission_defaults_preserve_time_and_full_allocation_segment(self):
        """Default submissions use a four-hour limit and one segment covering all allocated nodes."""
        for prefill_count, decode_count in ((1, 1), (1, 4), (4, 4)):
            with self.subTest(prefill=prefill_count, decode=decode_count):
                _, _, _, calls = self.capture_submission(
                    "--config",
                    "benchmark.yaml",
                    env={"NUM_PREFILL_NODES": str(prefill_count), "NUM_DECODE_NODES": str(decode_count)},
                )
                self.assertEqual(len(calls), 2)
                self.assertIn(f"--nodes={prefill_count + decode_count}", calls[0])
                self.assertEqual(
                    [arg for arg in calls[0] if arg.startswith("--segment=")],
                    [f"--segment={prefill_count + decode_count}"],
                )
                self.assertIn("--time=04:00:00", calls[0])
                self.assertIn("--ntasks-per-node=1", calls[0])
                self.assertIn("--exclusive", calls[0])
                self.assertIn("--dependency=afterany:12345", calls[1])

    def test_segment_controls_resolve_to_one_submission_argument(self) -> None:
        """Use SEGMENT or the calculated node count without duplicate submission arguments."""
        cases = (
            ({}, "8"),
            ({"NUM_NODES": "99"}, "8"),
            ({"SEGMENT": "2"}, "2"),
            ({"SEGMENT": "4"}, "4"),
            ({"SEGMENT": ""}, "8"),
        )
        for mode in ("independent", "coupled"):
            for eval_args in ((), ("--config", "benchmark.yaml")):
                for segment_env, expected in cases:
                    with self.subTest(mode=mode, evaluation=bool(eval_args), controls=segment_env):
                        _, _, _, calls = self.capture_submission(
                            *eval_args, env={"VLLM_PD_DEPLOYMENT_MODE": mode} | segment_env
                        )
                        self.assertEqual(len(calls), 2 if eval_args else 1)
                        self.assertEqual(
                            [arg for arg in calls[0] if arg.startswith("--segment=")], [f"--segment={expected}"]
                        )
                        if eval_args:
                            self.assertFalse(any(arg.startswith("--segment=") for arg in calls[1]))

    def test_submission_overrides_do_not_change_cleanup_allocation(self) -> None:
        """Apply custom walltime and segment size only to the main job, leaving cleanup CPU-only and short."""
        _, _, _, calls = self.capture_submission(
            "--config", "benchmark.yaml", env={"SBATCH_TIMELIMIT": "7-00:00:00", "SEGMENT": "4"}
        )
        self.assertEqual(len(calls), 2)
        self.assertIn("--time=7-00:00:00", calls[0])
        self.assertEqual([arg for arg in calls[0] if arg.startswith("--segment=")], ["--segment=4"])
        self.assertIn("--time=00:30:00", calls[1])
        self.assertIn("--nodes=1", calls[1])
        self.assertIn("--partition=cpu", calls[1])
        self.assertIn("--qos=cpu-normal", calls[1])
        self.assertIn("--gres=none", calls[1])
        self.assertFalse(any(arg.startswith("--segment=") for arg in calls[1]))

    def test_walltime_override_and_cleanup_isolation(self) -> None:
        """SBATCH_TIMELIMIT overrides the main job's default; cleanup has its own walltime."""
        for overrides, expected in (
            ({}, "04:00:00"),
            ({"SBATCH_TIMELIMIT": "06:00:00"}, "06:00:00"),
            ({"SBATCH_TIMELIMIT": "7-00:00:00"}, "7-00:00:00"),
            ({"SBATCH_TIMELIMIT": ""}, "04:00:00"),
        ):
            for mode in ("pd", "aggregated"):
                with self.subTest(overrides=overrides, mode=mode):
                    _, _, _, calls = self.capture_submission(
                        "--config", "benchmark.yaml", env={"VLLM_MODE": mode} | overrides
                    )
                    self.assertEqual([arg for arg in calls[0] if arg.startswith("--time=")], [f"--time={expected}"])
                    self.assertIn("--time=00:30:00", calls[1])
                    self.assertFalse(any(arg.startswith("--segment=") for arg in calls[1]))

    def test_invalid_launcher_controls_are_rejected_before_submission(self) -> None:
        """Reject invalid serving and deployment modes without submitting any job."""
        stub = 'sbatch() { printf "unexpected-submission\\n"; }; source "$@"'
        cases = {
            "VLLM_PD_DEPLOYMENT_MODE": (("bad", "COUPLED"), 1),
            "VLLM_MODE": (("bad", "PD"), 1),
            "VLLM_ENGINES_PER_NODE": (("0", "3", "bad"), 1),
            "MOONCAKE_CACHE_TRACE": (("true", "2", "bad"), 1),
        }
        for name, (values, expected_status) in cases.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    status, stdout, stderr = self.run_shell(stub, str(SCRIPT), env={name: value})
                    self.assertEqual(status, expected_status, stderr)
                    self.assertNotIn("unexpected-submission", stdout)
                    self.assertIn(name, stderr)

    def test_serving_only_skips_evaluation_and_cleanup_submission(self) -> None:
        """Run only the serving step without eval arguments and preserve its success or failure status."""
        self.require_batch_bash()
        stubs = r"""
scontrol() { printf '%s\n' node0 node1 node2 node3 node4 node5 node6 node7; }
# Keep captured argv separate from the launcher's startup messages on stdout.
srun() { { printf '%s\0' "$@"; printf '\0'; } >&2; return "$TEST_SERVER_STATUS"; }
"""
        for mode in ("independent", "coupled"):
            for server_status in (0, 7):
                with self.subTest(mode=mode, server_status=server_status):
                    _, _, batch_command, calls = self.capture_submission(
                        env={"VLLM_PD_DEPLOYMENT_MODE": mode, "EXPERIMENT_NAME": "", "EXPORT_TO_CSV": "1"}
                    )
                    self.assertEqual(len(calls), 1)
                    self.assertIn("--job-name=gym-vllm_only-launcher-test", calls[0])
                    status, stdout, stderr = self.run_shell(
                        stubs + batch_command,
                        env={
                            "SLURM_JOB_NODELIST": "test-nodes",
                            "SLURM_SUBMIT_DIR": "/test",
                            "SLURM_CPUS_ON_NODE": "64",
                            "vllm_command": "fake-serving-command",
                            "eval_command": "fake-eval-command",
                            "TEST_SERVER_STATUS": str(server_status),
                        },
                    )
                    self.assertEqual(status, server_status, stderr)
                    steps = stderr.removesuffix("\0\0").split("\0\0")
                    self.assertEqual(len(steps), 1)
                    args = steps[0].split("\0")
                    self.assertIn("--nodes=8", args)
                    self.assertIn("--ntasks=8", args)
                    self.assertIn("--kill-on-bad-exit=1", args)
                    self.assertIn("fake-serving-command", args)
                    self.assertNotIn("--overlap", args)

    def test_default_evaluation_settings_are_unchanged(self):
        """Leave concurrency and resume to Gym and preserve timestamped output naming by default."""
        args = self.eval_arguments()
        self.assertEqual(self.settings(args, "num_samples_in_parallel"), [])
        self.assertEqual(self.settings(args, "resume_from_cache"), [])
        self.assertIn("++output_jsonl_fpath=results/launcher-test/slurm_job_id_12345/date_20260909_120000.jsonl", args)

    def test_explicit_concurrency_arguments_are_preserved(self):
        """Pass explicit concurrency values through to Gym without replacing or duplicating them."""
        for prefix in ("", "+", "++"):
            for value in (16, 32, 512):
                with self.subTest(prefix=prefix, value=value):
                    override = f"{prefix}num_samples_in_parallel={value}"
                    args = self.eval_arguments(override)
                    self.assertEqual(self.settings(args, "num_samples_in_parallel"), [override])

    def test_explicit_resume_arguments_are_preserved(self):
        """Pass explicit resume values through to Gym without changing the supplied output path."""
        for prefix in ("", "+", "++"):
            for value in ("true", "false"):
                with self.subTest(prefix=prefix, value=value):
                    override = prefix + "resume_from_cache=" + value
                    args = self.eval_arguments(override, env={"ROLLOUTS_FPATH": "results/existing/resumable.jsonl"})
                    self.assertEqual(self.settings(args, "resume_from_cache"), [override])
                    self.assertIn("++output_jsonl_fpath=results/existing/resumable.jsonl", args)

    def test_resume_without_fixed_path_uses_restart_timestamp(self):
        """Show that enabling resume alone still selects a new output path when the same job restarts."""
        for timestamp in ("20260909_120000", "20260909_180000"):
            with self.subTest(timestamp=timestamp):
                args = self.eval_arguments("++resume_from_cache=true", env={"TEST_DATE": timestamp})
                self.assertEqual(self.settings(args, "resume_from_cache"), ["++resume_from_cache=true"])
                self.assertIn(
                    f"++output_jsonl_fpath=results/launcher-test/slurm_job_id_12345/date_{timestamp}.jsonl", args
                )

    def test_explicit_resume_keeps_output_path_across_restarts(self):
        """Keep the supplied resume path across requeues and new job IDs, with timestamped logs and W&B names."""
        for job_id in ("12345", "12346"):
            for timestamp in ("20260909_120000", "20260909_180000"):
                with self.subTest(job_id=job_id, timestamp=timestamp):
                    args = self.eval_arguments(
                        "++resume_from_cache=true",
                        env={
                            "ROLLOUTS_FPATH": "results/existing/resumable.jsonl",
                            "SLURM_JOB_ID": job_id,
                            "TEST_DATE": timestamp,
                        },
                    )
                    self.assertEqual(self.settings(args, "resume_from_cache"), ["++resume_from_cache=true"])
                    self.assertIn("++output_jsonl_fpath=results/existing/resumable.jsonl", args)
                    experiment_name = f"launcher-test/slurm_job_id_{job_id}/date_{timestamp}"
                    self.assertIn(f"+wandb_name={experiment_name}", args)
                    self.assertIn(f"+nemo_gym_log_dir=results/{experiment_name}/logs", args)

    def test_coupled_router_manages_worker_readiness(self) -> None:
        """Start the router with a worker startup deadline even before health probes would succeed."""
        _, command = self.generate_commands(env={"VLLM_PD_DEPLOYMENT_MODE": "coupled"})
        stubs = r"""
VLLM_COMMON_ARGS=(--common-test common)
VLLM_PREFILL_ARGS=(--prefill-test producer)
vllm() {
    touch "$TEST_STATE_DIR/prefill-started"
    while true; do "$TEST_SLEEP" 0.01; done
}
curl() { printf 'unexpected-health-probe\n'; return 28; }
sleep() { "$TEST_SLEEP" 0.01; }
hostname() { printf 'node0\n'; }
vllm-router() {
    while [[ ! -f "$TEST_STATE_DIR/prefill-started" ]]; do "$TEST_SLEEP" 0.01; done
    printf '%s\0' "$@"
    kill -TERM "$$"
}
"""
        status, stdout, stderr = self.run_shell(stubs + command, env={"TEST_STATE_DIR": self.workdir})
        self.assertEqual(status, 143, stderr)
        self.assertEqual(stderr, "")
        self.assert_router_arguments(stdout.rstrip("\0").split("\0"), ["http://node0:8001"], ["http://node4:8001"])

    def run_coupled_lifecycle(
        self, *, exit_role: str = "", exit_status: int = 0, shutdown_signal: str = "", exit_immediately: bool = False
    ) -> tuple[int, str, str]:
        _, command = self.generate_commands(env={"VLLM_PD_DEPLOYMENT_MODE": "coupled"})
        stubs = r"""
VLLM_COMMON_ARGS=(--common-test common)
VLLM_PREFILL_ARGS=(--prefill-test producer)
run_service() {
    local role=$1
    trap 'printf "%s-stopped\n" "$role"; exit 0' TERM
    printf '%s-started\n' "$role"
    touch "$TEST_STATE_DIR/$role-ready"
    if [[ "$role" == "$TEST_EXIT_ROLE" ]]; then
        # Synchronize on real process startup, not an assumed sleep duration.
        if [[ "$TEST_EXIT_IMMEDIATELY" == 0 ]]; then wait_for_services; fi
        printf '%s-exited\n' "$role"
        return "$TEST_EXIT_STATUS"
    fi
    if [[ "$role" == router && -n "$TEST_SHUTDOWN_SIGNAL" ]]; then
        wait_for_services
        # $$ remains the supervising shell's PID inside a background function.
        kill -s "$TEST_SHUTDOWN_SIGNAL" "$$"
    fi
    while true; do "$TEST_SLEEP" 0.01; done
}
vllm() { run_service prefill; }
vllm-router() { run_service router; }
wait_for_services() {
    while [[ ! -f "$TEST_STATE_DIR/prefill-ready" || ! -f "$TEST_STATE_DIR/router-ready" ]]; do
        "$TEST_SLEEP" 0.01
    done
}
sleep() { "$TEST_SLEEP" 0.01; }
hostname() { printf 'node0\n'; }
"""
        with TemporaryDirectory(prefix="gym-coupled-lifecycle-") as state_dir:
            return self.run_shell(
                stubs + command,
                env={
                    "TEST_STATE_DIR": state_dir,
                    "TEST_EXIT_ROLE": exit_role,
                    "TEST_EXIT_STATUS": str(exit_status),
                    "TEST_SHUTDOWN_SIGNAL": shutdown_signal,
                    "TEST_EXIT_IMMEDIATELY": str(int(exit_immediately)),
                },
            )

    def test_prefill_exit_after_router_start_stops_router(self):
        """Treat a prefill exit after router startup as a failure and stop the router."""
        for exit_status in (0, 7):
            with self.subTest(exit_status=exit_status):
                status, stdout, stderr = self.run_coupled_lifecycle(exit_role="prefill", exit_status=exit_status)
                expected_status = exit_status or 1
                self.assertEqual(status, expected_status, stderr)
                self.assertIn("router-started\n", stdout)
                self.assertIn("prefill-exited\n", stdout)
                self.assertIn("router-stopped\n", stdout)
                self.assertIn(f"prefill process exited after startup (status={expected_status})", stderr)

    def test_router_exit_after_startup_stops_prefill(self):
        """Propagate unexpected router exits as failures and stop prefill."""
        for exit_status in (0, 9):
            with self.subTest(exit_status=exit_status):
                status, stdout, stderr = self.run_coupled_lifecycle(exit_role="router", exit_status=exit_status)
                expected_status = exit_status or 1
                self.assertEqual(status, expected_status, stderr)
                self.assertIn("router-exited\n", stdout)
                self.assertIn("prefill-stopped\n", stdout)
                self.assertIn(f"router process exited after startup (status={expected_status})", stderr)

    def test_coupled_shutdown_signals_stop_both_processes(self):
        """Stop both services on SIGTERM or SIGINT while preserving the cancellation exit status."""
        for signal_name, expected_status in (("TERM", 143), ("INT", 130)):
            with self.subTest(signal=signal_name):
                status, stdout, stderr = self.run_coupled_lifecycle(shutdown_signal=signal_name)
                self.assertEqual(status, expected_status, stderr)
                self.assertIn("prefill-stopped\n", stdout)
                self.assertIn("router-stopped\n", stdout)
                self.assertNotIn("ERROR:", stderr)

    def test_immediate_prefill_exit_is_detected(self) -> None:
        """Propagate a prefill startup failure without waiting for worker readiness."""
        status, _, stderr = self.run_coupled_lifecycle(exit_role="prefill", exit_status=7, exit_immediately=True)
        self.assertEqual(status, 7, stderr)
        self.assertIn("prefill process exited after startup (status=7)", stderr)
