# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "benchmarks/nemotron_3.5_super/reward_profiling/scripts/03_run_single.sh"
BASH = shutil.which("bash")
GPUS = ("GPU-d", "GPU-b", "GPU-a", "GPU-c")
FULL_NODE = ",".join(GPUS)

pytestmark = pytest.mark.skipif(BASH is None, reason="03_run_single.sh tests require Bash")

# Stand-ins for the services each node starts. Each records how it was started, then runs until it is
# stopped, except TEST_EXIT_ROLE, which exits with TEST_EXIT_STATUS once TEST_ENGINES engines have started.
SERVICE_STUBS = r"""
hostname() { printf 'node%s\n' "$SLURM_PROCID"; }
sleep() { command sleep 0.01; }
curl() { printf '%s\n' "${*: -1}" >> "$TEST_STATE_DIR/curl.log"; }
engines_started() {
    local count=0 file
    for file in "$TEST_STATE_DIR"/engine-*.ready; do
        if [[ -e "$file" ]]; then count=$((count + 1)); fi
    done
    (( count >= TEST_ENGINES ))
}
run_service() {
    local role=$1
    trap 'printf "%s-stopped\n" "$role"; exit 0' TERM
    touch "$TEST_STATE_DIR/$role.ready"
    if [[ "$role" == "$TEST_EXIT_ROLE" ]]; then
        until engines_started; do command sleep 0.01; done
        return "$TEST_EXIT_STATUS"
    fi
    while true; do command sleep 0.01; done
}
vllm() {
    printf '%s\0' "$CUDA_VISIBLE_DEVICES" "$VLLM_NIXL_SIDE_CHANNEL_PORT" "${VLLM_RPC_BASE_PATH:-}" \
        "${MOONCAKE_CONFIG_PATH:-}" "$@" > "$TEST_STATE_DIR/engine-$CUDA_VISIBLE_DEVICES.args"
    run_service "engine-$CUDA_VISIBLE_DEVICES"
}
vllm-router() {
    printf '%s\0' "$@" > "$TEST_STATE_DIR/router.args"
    run_service router
}
mooncake_master() {
    printf '%s\0' "$@" > "$TEST_STATE_DIR/mooncake_master.args"
    run_service mooncake_master
}
"""


def base_env(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Captures the command every node runs instead of submitting the job.
    sbatch = bin_dir / "sbatch"
    sbatch.write_text('#!/bin/bash\nprintf "%s" "$vllm_command" > "$TEST_COMMAND_PATH"\n')
    sbatch.chmod(0o755)
    # The image's Mooncake packages, for the import check before the master starts.
    mooncake = tmp_path / "python" / "mooncake"
    mooncake.mkdir(parents=True)
    (mooncake / "__init__.py").write_text("")
    (mooncake / "engine.py").write_text("class TransferEngine:\n    pass\n")
    (mooncake / "store.py").write_text("class MooncakeDistributedStore:\n    pass\n")
    (tmp_path / "sweep").mkdir()
    return {
        "PATH": os.pathsep.join([str(bin_dir), str(Path(sys.executable).parent), os.defpath]),
        "PYTHONPATH": str(tmp_path / "python"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "USER": "run-single-test",
        "SWEEP_DIR": str(tmp_path / "sweep"),
        "MODEL": "/test/model",
        "CONTAINER": "/test/image.sqsh",
        "ENV_YAML": str(tmp_path / "missing-env.yaml"),
        "NUM_PREFILL_NODES": "1",
        "NUM_DECODE_NODES": "1",
        "TEST_COMMAND_PATH": str(tmp_path / "node_command.sh"),
        "MOONCAKE_CONFIG_PATH": str(tmp_path / "mooncake.json"),
        "SLURM_JOB_ID": "12345",
        "ALL_NODES": "node0 node1",
        "CUDA_VISIBLE_DEVICES": FULL_NODE,
    }


def node_command(env: dict[str, str]) -> str:
    result = subprocess.run(
        [BASH, str(SCRIPT)], env=env, cwd=REPO, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    return Path(env["TEST_COMMAND_PATH"]).read_text()


def run_node(
    tmp_path: Path,
    command: str,
    env: dict[str, str],
    *,
    rank: int,
    exit_role: str,
    engines: int,
    exit_status: int = 7,
) -> tuple[int, str, str, dict[str, list[str]], Path]:
    state = tmp_path / f"state-{rank}-{exit_role}"
    state.mkdir()
    proc = subprocess.Popen(
        [BASH, "--noprofile", "--norc", "-c", SERVICE_STUBS + command],
        env=env
        | {
            "SLURM_PROCID": str(rank),
            "TEST_STATE_DIR": str(state),
            "TEST_EXIT_ROLE": exit_role,
            "TEST_ENGINES": str(engines),
            "TEST_EXIT_STATUS": str(exit_status),
        },
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        pytest.fail(f"Node command did not terminate. stdout={stdout!r}, stderr={stderr!r}")
    recorded = {path.stem: path.read_text().rstrip("\0").split("\0") for path in state.glob("*.args")}
    return proc.returncode, stdout, stderr, recorded, state


def values(args: list[str], flag: str) -> list[str]:
    return [args[index + 1] for index, arg in enumerate(args) if arg == flag]


def test_default_config_starts_four_dwdp_prefill_engines_with_mooncake(tmp_path: Path) -> None:
    env = base_env(tmp_path)
    command = node_command(env)
    assert 'source "benchmarks/nemotron_3.5_super/vllm_configs/nemotron_3.5_super.sh"' in command
    assert "export FLASHINFER_PRIMS_TS_DEFER_NVFP4_TOKEN_SCALE=1" in command

    status, stdout, stderr, recorded, _ = run_node(tmp_path, command, env, rank=0, exit_role="router", engines=4)

    assert status == 7, stderr
    rpc_paths = set()
    for rank, gpu in enumerate(GPUS):
        device, nixl_port, rpc_path, mooncake_config, *args = recorded[f"engine-{gpu}"]
        assert (device, nixl_port) == (gpu, str(5600 + rank))
        assert values(args, "--port") == [str(8001 + rank)]
        assert mooncake_config == env["MOONCAKE_CONFIG_PATH"]
        for flag in (
            "--tensor-parallel-size",
            "--data-parallel-size",
            "--data-parallel-size-local",
            "--api-server-count",
        ):
            assert values(args, flag) == ["1"]
        assert values(args, "--moe-backend") == ["flashinfer_prims"]
        assert [json.loads(config) for config in values(args, "--dwdp-config")] == [
            {"world_size": 4, "port": 29590, "timeout_seconds": 3600, "merge_free": True, "rank": rank}
        ]
        rpc_paths.add(rpc_path)
        assert f"engine-{gpu}-stopped" in stdout
    assert len(rpc_paths) == 4
    assert not Path(next(iter(rpc_paths))).parent.exists(), "the engines' RPC directories were not removed"

    router = recorded["router"]
    assert values(router, "--prefill") == [f"http://node0:{port}" for port in range(8001, 8005)]
    assert values(router, "--decode") == ["http://node1:8001"]
    assert values(router, "--worker-startup-timeout-secs") == ["1800"]

    assert "mooncake_master" in recorded
    assert "mooncake_master-stopped" in stdout
    mooncake = json.loads(Path(env["MOONCAKE_CONFIG_PATH"]).read_text())
    assert (mooncake["mode"], mooncake["master_server_address"]) == ("embedded", "node0:50051")


def test_decode_node_waits_for_the_mooncake_master_on_the_first_node(tmp_path: Path) -> None:
    env = base_env(tmp_path)
    command = node_command(env)

    status, _, stderr, recorded, state = run_node(
        tmp_path, command, env, rank=1, exit_role=f"engine-{FULL_NODE}", engines=1
    )

    assert status == 7, stderr
    assert set(recorded) == {f"engine-{FULL_NODE}"}
    device, nixl_port, rpc_path, mooncake_config, *args = recorded[f"engine-{FULL_NODE}"]
    assert (device, nixl_port, rpc_path) == (FULL_NODE, "5700", "")
    assert mooncake_config == env["MOONCAKE_CONFIG_PATH"]
    assert values(args, "--port") == ["8001"]
    assert values(args, "--data-parallel-size") == ["4"]
    assert "--dwdp-config" not in args
    assert (state / "curl.log").read_text().splitlines() == ["http://node0:9003/health"]


def test_prefill_engine_exit_stops_every_service_on_the_node(tmp_path: Path) -> None:
    """vLLM can exit 0 when its engine dies, so any exit must fail the node."""
    env = base_env(tmp_path)
    command = node_command(env)

    status, stdout, stderr, recorded, _ = run_node(
        tmp_path, command, env, rank=0, exit_role="engine-GPU-b", engines=4, exit_status=0
    )

    assert status == 1, stderr
    assert "prefill engine or router process" in stderr
    assert set(recorded) == {f"engine-{gpu}" for gpu in GPUS} | {"router", "mooncake_master"}
    for role in recorded:
        if role != "engine-GPU-b":
            assert f"{role}-stopped" in stdout


def test_one_prefill_engine_without_mooncake_keeps_the_config_arguments(tmp_path: Path) -> None:
    config = tmp_path / "one_engine.sh"
    config.write_text(
        "VLLM_COMMON_ARGS=(--tensor-parallel-size 1)\n"
        "VLLM_PREFILL_ARGS=(--data-parallel-size 4 --data-parallel-size-local 4 --enable-expert-parallel)\n"
        "VLLM_DECODE_ARGS=(--data-parallel-size 4)\n"
    )
    env = base_env(tmp_path) | {
        "VLLM_CONFIG": str(config),
        "VLLM_PREFILL_ENGINES_PER_NODE": "1",
        "ENABLE_MOONCAKE": "0",
        "NUM_PREFILL_NODES": "2",
        "ALL_NODES": "node0 node1 node2",
    }
    del env["MOONCAKE_CONFIG_PATH"]
    command = node_command(env)

    status, stdout, stderr, recorded, _ = run_node(
        tmp_path, command, env, rank=0, exit_role=f"engine-{FULL_NODE}", engines=1
    )

    assert status == 7, stderr
    assert set(recorded) == {f"engine-{FULL_NODE}", "router"}
    device, nixl_port, rpc_path, mooncake_config, *args = recorded[f"engine-{FULL_NODE}"]
    assert (device, nixl_port, rpc_path, mooncake_config) == (FULL_NODE, "5600", "", "")
    assert args == [
        "serve",
        "/test/model",
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        "4",
        "--data-parallel-size-local",
        "4",
        "--enable-expert-parallel",
        "--host",
        "node0",
        "--port",
        "8001",
    ]
    router = recorded["router"]
    assert values(router, "--prefill") == ["http://node0:8001", "http://node1:8001"]
    assert values(router, "--decode") == ["http://node2:8001"]
    assert "router-stopped" in stdout


@pytest.mark.parametrize("image", ["warmed", "plain", "unverified"])
def test_engines_use_the_caches_a_warmed_image_ships(tmp_path: Path, image: str) -> None:
    """Without the image's caches every engine tunes its kernels at startup, which outlasts the router's wait."""
    env = base_env(tmp_path)
    command = node_command(env)
    setup = "baked_cache=" + command.split("baked_cache=", 1)[1].split("if [[ $(ulimit -Hn)", 1)[0]
    image_root = tmp_path / "opt"
    setup = setup.replace("/opt", str(image_root))
    cache = image_root / "flashinfer-autotune-cache"
    cache.mkdir(parents=True)
    calls = tmp_path / "verify.calls"
    if image != "plain":
        for marker in (".baked", ".startup-plans-baked", ".cute-cache-baked"):
            (cache / marker).touch()
        verified = "FLASHINFER_REPLAY_VERIFIED=1\n" if image == "warmed" else ""
        (image_root / "flashinfer-build.env").write_text(f"FLASHINFER_SHA=abc\n{verified}")
        (image_root / "verify-flashinfer.py").write_text(
            "import os, sys\n"
            f"open({str(calls)!r}, 'w').write(' '.join([os.environ['FLASHINFER_DISABLE_JIT'], *sys.argv[1:]]))\n"
        )
    inspect = "\n".join(
        f'printf "%s\\n" "${{{name}-unset}}"'
        for name in (
            "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
            "VLLM_CACHE_ROOT",
            "VLLM_ENABLE_STARTUP_PLAN",
            "CUTE_DSL_CACHE_DIR",
            "FLASHINFER_WORKSPACE_BASE",
        )
    )

    result = subprocess.run(
        [BASH, "--noprofile", "--norc", "-c", "set -euo pipefail\n" + setup + inspect],
        env=env | {"FLASHINFER_WORKSPACE_BASE": str(tmp_path / "workspace")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )

    if image == "unverified":
        assert result.returncode == 1
        assert "unverified ReplaySSM kernels" in result.stderr
        assert not calls.exists()
        return
    assert result.returncode == 0, result.stderr
    exported = result.stdout.splitlines()[-5:]
    if image == "plain":
        assert exported == ["unset", "unset", "unset", "unset", str(tmp_path / "workspace")]
        assert not calls.exists()
        return
    assert exported[:4] == [str(cache), str(image_root / "vllm-cache"), "1", str(image_root / "prims-cute-cache")]
    assert exported[4].startswith(str(tmp_path / "workspace" / "flashinfer-builds") + "/")
    assert calls.read_text() == f"1 --verify {image_root / 'flashinfer-warmup.env'}"


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("VLLM_PREFILL_ENGINES_PER_NODE", "3", "VLLM_PREFILL_ENGINES_PER_NODE must be 1, 2, or 4."),
        ("ENABLE_MOONCAKE", "yes", "ENABLE_MOONCAKE must be 0 or 1."),
    ],
)
def test_invalid_serving_settings_fail_before_submission(tmp_path: Path, name: str, value: str, message: str) -> None:
    env = base_env(tmp_path) | {name: value}

    result = subprocess.run(
        [BASH, str(SCRIPT)], env=env, cwd=REPO, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 2
    assert message in result.stderr
    assert not Path(env["TEST_COMMAND_PATH"]).exists()
