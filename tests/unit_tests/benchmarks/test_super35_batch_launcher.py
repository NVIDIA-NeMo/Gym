# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real launch scripts without Slurm jobs, installs, or model calls."""

import json
import os
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from benchmarks.lmarena_v2 import prepare as lmarena_prepare
from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.rollouts.rollout_collection import (
    RolloutCollectionConfig,
    RolloutCollectionHelper,
    _environment_server_for_agent,
    _environment_servers_by_agent,
)


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = Path("benchmarks/nemotron_3.5_super")
SUBMIT = BENCHMARK / "submit_batch.sh"
SERVING = BENCHMARK / "vllm_configs/batched.sh"
BUILDER = BENCHMARK / "build_eval_container.sh"


def run_shell(script: str, root: Path, env: dict[str, str], *, timeout: float = 30) -> subprocess.CompletedProcess:
    """Run only local shell logic with a bounded lifetime.

    The script runs in its own process group, and the whole group is killed when the call returns.
    A timeout would otherwise kill only `bash` and leave its children running.
    """
    process = subprocess.Popen(
        ["bash", "--noprofile", "--norc", "-c", script],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


def read_args(path: Path) -> list[str]:
    """Read argument boundaries recorded by the command stubs."""
    return path.read_bytes().decode().split("\0")[:-1]


@pytest.fixture
def checkout(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Copy just the published entrypoint's files, with fake model and Slurm binaries."""
    for path in (
        SUBMIT,
        SERVING,
        BUILDER,
        BENCHMARK / "sbatch_external_vllm.sh",
        BENCHMARK / "save_warmed_vllm_container.py",
        BENCHMARK / "batch_configs/core.yaml",
        BENCHMARK / "batch_configs/swe.yaml",
    ):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in ("config.json", "chat_template.jinja", "ultra_v3_reasoning_parser.py"):
        (checkpoint / name).touch()
    (tmp_path / "container.sqsh").touch()
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stubs = {
        "preflight": (
            '#!/bin/bash\nprintf "%s\\0" "$@" > "$CAPTURE/preflight-args"\n'
            'cat > "$CAPTURE/preflight.py"\nexit "${PREFLIGHT_STATUS:-0}"\n'
        ),
        "sbatch": (
            "#!/bin/bash\nset -euo pipefail\n"
            'if [[ "$*" != *--dependency=* ]]; then\n'
            '  printf "%s\\0" "$@" > "$CAPTURE/sbatch-args"\n'
            '  printf "%s" "$eval_command" > "$CAPTURE/eval-command"\n'
            '  printf "%s" "$GYM_BATCH_ARGS" > "$CAPTURE/gym-batch-args"\n'
            '  printf "%s\\0" "$SBATCH_ACCOUNT" "$SBATCH_PARTITION" "$MODEL" "$MODEL_NAME" '
            '"$MOUNTS" "$VLLM_CONFIG" "${ROLLOUTS_FPATH:-}" > "$CAPTURE/launch-env"\n'
            "fi\nprintf '12345\\n'\n"
        ),
    }
    for name, contents in stubs.items():
        stub = stub_dir / name
        stub.write_text(contents)
        stub.chmod(0o755)
    # Never inherit real credentials, Slurm settings, or exported shell functions.
    env = {
        "PATH": f"{stub_dir}:{os.environ['PATH']}",
        "USER": "batch-test",
        "MODEL": str(checkpoint),
        "MODEL_NAME": "test-model",
        "CONTAINER": str(tmp_path / "container.sqsh"),
        "SBATCH_ACCOUNT": "test-account",
        "SBATCH_PARTITION": "batch_long",
        "SBATCH_TIMELIMIT": "20:00:00",
        "EXPERIMENT_NAME": "batch-test",
        "GYM_PYTHON": str(stub_dir / "preflight"),
        "CAPTURE": str(tmp_path),
    }
    return tmp_path, env


EVAL_STUBS = r"""
set -euo pipefail
source() {
    if [[ "$1" != /opt/Gym_venv/bin/activate ]]; then builtin source "$@"; fi
}
cd() { if [[ "$1" != /opt/Gym ]]; then builtin cd "$@"; fi; }
uv() { echo UNEXPECTED_INSTALL; return 99; }
python() {
    printf '%s\0' "$@" > "$CAPTURE/dependency-check-args"
    cat > "$CAPTURE/dependency-check.py"
    return "${DRIVER_STATUS:-0}"
}
getent() { printf '127.0.0.1 router\n'; }
gym() {
    printf '%s\0' "$@" > "$CAPTURE/$2-args"
    if [[ "$1 $2" == 'env prefetch' ]]; then return 99; fi
}
"""


def run_evaluation(root: Path, env: dict[str, str], **settings: str) -> subprocess.CompletedProcess:
    """Execute the generated evaluation command with its external effects stubbed."""
    return run_shell(
        EVAL_STUBS + (root / "eval-command").read_text(),
        root,
        {
            **env,
            "ROUTER_NODE": "router",
            "ALL_NODES": "router node1 node2 node3",
            "SLURM_JOB_ID": "12345",
            "SLURM_JOB_USER": "batch-test",
            "GYM_BATCH_ARGS": (root / "gym-batch-args").read_text(),
            **settings,
        },
    )


@pytest.mark.parametrize("batch", ["core", "swe"])
def test_submit_forwards_settings_to_dependency_check_prepare_and_run(checkout, batch: str) -> None:
    """The full path uses caller settings and preserves Hydra argument boundaries."""
    root, env = checkout
    env.update(ROLLOUTS_FPATH="results/existing.jsonl", MOUNTS="/shared/data:/shared/data:ro")
    config = root / "custom.yaml"
    config.touch()
    overrides = [
        "++resume_from_cache=true",
        "++num_repeats_add_seed={_default:false,one:true}",
        '++description="literal $(touch INJECTED); spaces and braces {a,b}"',
    ]
    args = ["--config", str(BENCHMARK / f"batch_configs/{batch}.yaml"), "--config", str(config), *overrides]
    # Invoke from outside the checkout; its location, not the caller's cwd, determines the root.
    command = shlex.join(["bash", str(root / SUBMIT), batch, "--config", str(config), *overrides])
    result = run_shell(command, root.parent, env)
    assert result.returncode == 0, result.stderr
    assert read_args(root / "preflight-args") == ["-", *args]
    assert "--time=20:00:00" in read_args(root / "sbatch-args")
    assert "--nodes=4" in read_args(root / "sbatch-args")
    account, partition, model, name, mounts, serving, output = read_args(root / "launch-env")
    assert (account, partition, model, name) == ("test-account", "batch_long", env["MODEL"], "test-model")
    assert mounts == f"{root}:{root},{root}:/opt/Gym,{model}:{model}:ro,/shared/data:/shared/data:ro"
    assert not (root / "results/batch-test/uv_venvs").exists()
    assert serving == str(root / SERVING)
    assert output == "results/existing.jsonl"
    result = run_evaluation(root, env)
    assert result.returncode == 0, result.stderr
    for name, prefix in (
        ("prepare", ["eval", "prepare"]),
        ("run", ["eval", "run"]),
    ):
        captured = read_args(root / f"{name}-args")
        assert captured[: 2 + len(args)] == [*prefix, *args]
    assert "++output_jsonl_fpath=results/existing.jsonl" in read_args(root / "run-args")
    assert read_args(root / "dependency-check-args") == ["-", *args]
    assert "+uv_venv_dir=/opt/uv_venvs" in read_args(root / "run-args")
    assert "+skip_venv_if_present=true" in read_args(root / "run-args")
    assert not (root / "prefetch-args").exists()
    assert "UNEXPECTED_INSTALL" not in result.stdout
    assert not (root / "INJECTED").exists()


def test_serving_config_exports_mamba_kv_transfer_settings() -> None:
    """Without the DS conv-state layout, vLLM's engine fails at startup under NIXL KV transfer."""
    script = f'source {SERVING} && printf "%s\\0%s" "$VLLM_SSM_CONV_STATE_LAYOUT" "$VLLM_USE_V2_MODEL_RUNNER"'
    result = run_shell(script, ROOT, {"PATH": os.environ["PATH"], "MODEL": "/checkpoint"})

    assert result.returncode == 0, result.stderr
    assert result.stdout.split("\0") == ["DS", "0"]


@pytest.mark.parametrize("check_only", [False, True])
def test_defaults_do_not_enable_resume_or_select_a_stable_output(checkout, check_only: bool) -> None:
    """A name alone never opts into cached results; --check never submits or creates a run."""
    root, env = checkout
    env.pop("SBATCH_TIMELIMIT")
    args = ["bash", str(SUBMIT), "swe", *(["--check"] if check_only else [])]
    result = run_shell(shlex.join(args), root, env)
    assert result.returncode == 0, result.stderr
    if check_only:
        assert not (root / "sbatch-args").exists()
        assert not (root / "results").exists()
    else:
        assert "--time=04:00:00" in read_args(root / "sbatch-args")
        result = run_evaluation(root, env)
        assert result.returncode == 0, result.stderr
        args = read_args(root / "run-args")
        assert not any(arg.startswith("++resume_from_cache=") for arg in args)
        assert any(arg.startswith("++output_jsonl_fpath=results/batch-test/slurm_job_id_12345/date_") for arg in args)


@pytest.mark.parametrize("missing", ["MODEL", "CONTAINER", "SBATCH_ACCOUNT", "SBATCH_PARTITION"])
def test_missing_required_setting_fails_before_submission(checkout, missing: str) -> None:
    """No checkpoint, image, account, or partition is silently inherited from the pilot."""
    root, env = checkout
    env.pop(missing)
    result = run_shell(f"bash {SUBMIT} swe", root, env)
    assert result.returncode != 0
    assert missing in result.stderr
    assert not (root / "sbatch-args").exists()


@pytest.mark.parametrize(
    "settings",
    [{"EXPERIMENT_NAME": "../escape"}, {"NUM_PREFILL_NODES": "0"}, {"MODEL_NAME": "model;touch INJECTED"}],
)
def test_invalid_launch_settings_fail_before_submission(checkout, settings: dict[str, str]) -> None:
    """Reject values that cannot safely enter the generated shell or result path."""
    root, env = checkout
    result = run_shell(f"bash {SUBMIT} swe", root, {**env, **settings})
    assert result.returncode != 0
    assert not (root / "preflight-args").exists()
    assert not (root / "sbatch-args").exists()
    assert not (root / "INJECTED").exists()


def test_preflight_failure_does_not_submit_or_create_run(checkout) -> None:
    """Invalid Gym configuration must fail before any GPU allocation is requested."""
    root, env = checkout
    result = run_shell(f"bash {SUBMIT} core", root, {**env, "PREFLIGHT_STATUS": "42"})
    assert result.returncode == 42
    assert not (root / "sbatch-args").exists()
    assert not (root / "results").exists()


def test_dependency_failure_prevents_evaluation(checkout) -> None:
    """An unusable prebuilt image fails before preparation; it is not repaired in the job."""
    root, env = checkout
    result = run_shell(f"bash {SUBMIT} swe", root, env)
    assert result.returncode == 0, result.stderr
    result = run_evaluation(root, env, DRIVER_STATUS="43")
    assert result.returncode == 1
    assert "Rebuild CONTAINER" in result.stderr
    assert not (root / "prepare-args").exists()
    assert not (root / "run-args").exists()


def test_serving_workers_do_not_install_gym_dependencies(checkout) -> None:
    """Both worker pools retain the pilot's four-GPU topology and untouched Python environment."""
    root, env = checkout
    result = run_shell(
        EVAL_STUBS
        + f'\nbuiltin source {SERVING}\nprintf "%s\\n" "${{VLLM_PREFILL_ARGS[*]}}" "${{VLLM_DECODE_ARGS[*]}}"',
        root,
        env,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("--tensor-parallel-size 4") == 2
    assert "UNEXPECTED_INSTALL" not in result.stdout
    assert not (root / "dependency-check-args").exists()
    assert not (root / "prefetch-args").exists()


@pytest.mark.parametrize("batch, expected_venvs", [("core", 16), ("swe", 4)])
@pytest.mark.parametrize("missing_file", [None, "bin/python", "bin/activate"])
def test_prebuilt_check_uses_resolved_server_environments(
    checkout, monkeypatch, capsys, batch: str, expected_venvs: int, missing_file: str | None
) -> None:
    """Check the real recipes' deduplicated image paths, rejecting absent or incomplete venvs."""
    # The generated dependency check imports Ray, which the evaluation image installs through the `ray` extra.
    pytest.importorskip("ray")
    root, env = checkout
    result = run_shell(f"bash {SUBMIT} {batch}", root, env)
    assert result.returncode == 0, result.stderr
    result = run_evaluation(root, env)
    assert result.returncode == 0, result.stderr

    (root / "env.yaml").write_text("{}\n")
    monkeypatch.chdir(root)
    monkeypatch.setenv("OPENSANDBOX_DOMAIN", "sandbox.example")
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "fixture-key")
    monkeypatch.setenv("NV_INFERENCE_API_KEY", "fixture-key")
    monkeypatch.setattr(sys, "argv", read_args(root / "dependency-check-args"))
    image_root = Path("/opt/uv_venvs")
    missing_venv = image_root / "responses_api_models/vllm_model/.venv"
    checked = set()
    original_exists = Path.exists

    def image_file_exists(path: Path) -> bool:
        if path.is_relative_to(image_root):
            checked.add(path.parent.parent)
            return missing_file is None or path != missing_venv / missing_file
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", image_file_exists)
    if missing_file:
        with pytest.raises(SystemExit, match=f"Missing prebuilt server environments:\\n{missing_venv}"):
            runpy.run_path(str(root / "dependency-check.py"), run_name="__main__")
    else:
        runpy.run_path(str(root / "dependency-check.py"), run_name="__main__")
        assert f"{expected_venvs} server environment paths checked; no packages installed" in capsys.readouterr().out
    assert len(checked) == expected_venvs


@pytest.mark.parametrize("batch", ["core", "swe"])
@pytest.mark.parametrize("valid", [True, False])
def test_check_runs_real_preflight_without_submitting(checkout, batch: str, valid: bool) -> None:
    """The actual embedded Python validates config and credentials without the user's env.yaml."""
    root, env = checkout
    # An explicit file prevents falling back to credentials in the installed checkout.
    (root / "env.yaml").write_text("{}\n")
    env.update(
        GYM_PYTHON=sys.executable,
        PYTHONPATH=str(ROOT),
        OPENSANDBOX_DOMAIN="sandbox.example",
        OPENSANDBOX_API_KEY="fixture-key" if valid else "dummy",
        NV_INFERENCE_API_KEY="fixture-key",
    )
    # The check imports Gym and resolves every benchmark config, which is CPU-bound and slows down in step with load.
    # The bound only stops a hung check; the call returns as soon as the check exits.
    result = run_shell(f"bash {SUBMIT} {batch} --check", root, env, timeout=300)
    assert (result.returncode == 0) is valid, result.stderr
    if valid:
        assert "PASS: Gym configuration resolves" in result.stdout
    else:
        assert "Missing connection setting: sandbox.opensandbox.connection.api_key" in result.stderr
    assert "fixture-key" not in result.stdout + result.stderr
    assert not (root / "sbatch-args").exists()
    assert not (root / "results").exists()


def test_swe_20261118_agents_inherit_shared_opencode_settings(monkeypatch) -> None:
    """Resolve runtime and context settings for all eleven pairings, including their explicit overrides."""
    from environment_servers.single_agent_turn_legacy.app import (
        SingleAgentTurnLegacyEnvironmentServer,
        SingleAgentTurnLegacyEnvironmentServerConfig,
    )
    from nemo_gym.client.server_client import ServerClient
    from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig, _session_opencode_config_error

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "fixture-key")
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                {"config_paths": [str(BENCHMARK / "batch_configs/swe_20261118.yaml")]},
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    rollout = RolloutCollectionConfig.model_validate(
        {**OmegaConf.to_container(config, resolve=True), "output_jsonl_fpath": "unused.jsonl"}
    )
    assert rollout.environment_routing_mode == "agent"
    routes = _environment_servers_by_agent(config)
    for benchmark in (
        "swe_rebench",
        "scale_swe",
        "swemer_v1",
        "swemer_v2",
        "swe_next",
        "deepswe_external1",
        "swemer_ultra",
        "r2e_gym",
        "swe_gym",
        "swemer_oml",
        "swe_internal_v1",
    ):
        agent_name = f"{benchmark}_opencode_sandboxed_agent"
        agent = config[agent_name].responses_api_agents.opencode_agent
        environment = config[f"{benchmark}_environment_server"].environment_servers.single_agent_turn_legacy
        assert environment.agent_server.name == agent_name
        assert _environment_server_for_agent(agent_name, routes) == f"{benchmark}_environment_server"
        assert environment.resources_tool_transports == []
        assert environment.max_concurrent_episodes is None
        typed_agent = OpenCodeAgentConfig.model_validate(
            OmegaConf.to_container(agent, resolve=True) | {"name": agent_name}
        )
        assert typed_agent.concurrency >= 5120
        assert _session_opencode_config_error(typed_agent.opencode_config) is None
        typed_environment = SingleAgentTurnLegacyEnvironmentServerConfig.model_validate(
            OmegaConf.to_container(environment, resolve=True) | {"name": f"{benchmark}_environment_server"}
        )
        adapter = SingleAgentTurnLegacyEnvironmentServer(
            config=typed_environment, server_client=MagicMock(spec=ServerClient, global_config_dict=config)
        )
        request = adapter._episode_request_from_row(
            {
                "agent_ref": {"name": agent_name},
                "task_source": agent_name,
                "responses_create_params": {"input": "Fix the bug"},
                "verifier_metadata": {"instance_id": "original-task"},
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "_ng_skip_token_capture": True,
            }
        )
        assert request.skip_token_capture is True
        assert request.task.task_id.taskset == agent_name
        assert request.task.task_input.task_data["verifier_metadata"] == {"instance_id": "original-task"}
        assert agent.resources_server is None
        assert agent.opencode_version == "1.17.11", benchmark
        assert agent.context_window == 262144, benchmark
        assert agent.timeout == 3600, benchmark
        assert agent.opencode_config.compaction.auto is False, benchmark
        assert agent.opencode_config.compaction.prune is False, benchmark
        assert agent.cache_prompt_date is True, benchmark
        assert agent.sandbox_executable_path == "/mnt/s3-data/data/harness/opencode/linux-x64/1.17.11/opencode", (
            benchmark
        )
        assert typed_agent.local_ripgrep_binary_path == Path(
            "/lustre/fs1/portfolios/nemotron/projects/nemotron_evals_dev/users/bxyu/pipeline/results/rg"
        ), benchmark
        assert agent.sandbox_ripgrep_path is None, benchmark
        assert agent.sandbox_ripgrep_sha256 == "f401154e2393f9002ac77e419f9ee5521c18f4f8cd3e32293972f493ba06fce7", (
            benchmark
        )
        resources = config[environment.resources_server.name].resources_servers[benchmark]
        assert resources.allowed_agents == ["opencode_agent"]
        env = resources.sandbox_config.env
        for key, value in {
            "OPENCODE_VERSION": "1.17.11",
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_SHARE": "1",
            "OPENCODE_DISABLE_MODELS_FETCH": "true",
        }.items():
            assert env[key] == value, (benchmark, key)


@pytest.mark.parametrize("devices", [None, "rdma_vf_rail0,rdma_vf_rail1", ""])
def test_aga_cluster_overrides_apply_to_warmup_and_run(monkeypatch: pytest.MonkeyPatch, devices: str | None) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PWD", "/scratch/gym")
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [str(BENCHMARK / "build_container_configs/current_sota_aga.yaml")],
                    "shared_run_warmup_env_vars": {} if devices is None else {"UCX_NET_DEVICES": devices},
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    expected_devices = "rdma_vf_rail0,rdma_vf_rail1,rdma_vf_rail2,rdma_vf_rail3" if devices is None else devices
    for stage in (config.warmup, config.run):
        assert stage.env.MOONCAKE_DEVICE_NAMES == expected_devices
        assert stage.env.MC_TE_FILTERS == expected_devices
        assert stage.env.UCX_NET_DEVICES == expected_devices
        assert stage.env.UCX_TLS == "rc_x,rc,dc_x,dc,cuda_copy,cuda_ipc"
        assert stage.env.UCX_RNDV_SCHEME == "get_zcopy"
        assert stage.env.UCX_RNDV_THRESH == "0"
        assert stage.env.NCCL_CUMEM_ENABLE == stage.env.NCCL_MNNVL_ENABLE == stage.env.NCCL_NVLS_ENABLE == "1"
        assert stage.env.WITH_NVIDIA_PEERMEM == "0"
        assert stage.env.SBATCH_CPU_QOS == "normal"
        assert (
            not {
                "NCCL_IB_HCA",
                "NCCL_IB_ADDR_FAMILY",
                "NCCL_IB_TIMEOUT",
                "NCCL_SOCKET_IFNAME",
                "NCCL_IB_ADAPTIVE_ROUTING",
                "NCCL_DEBUG",
                "NCCL_NET_PLUGIN",
            }
            & stage.env.keys()
        )
        assert stage.env.LOCAL_RIPGREP_BINARY_PATH == (
            "/scratch/fsw/portfolios/coreai/projects/coreai_dlalgo_nemogym/users/bxyu/pipeline/results/rg"
        )
        assert stage.env.MOUNTS == "/scratch:/scratch,/scratch/gym:/scratch/gym,/scratch/gym:/opt/Gym"
    assert config.warmup.env.MODEL == config.run.env.MODEL
    assert config.warmup.env.NUM_PREFILL_NODES == config.warmup.env.NUM_DECODE_NODES == 1
    assert config.run.env.NUM_PREFILL_NODES == config.run.env.NUM_DECODE_NODES == 2


def test_sandbox_utils_accepts_cluster_ripgrep_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("LOCAL_RIPGREP_BINARY_PATH", "/scratch/gym/results/rg")
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [
                        "responses_api_models/vllm_model/configs/vllm_model.yaml",
                        "benchmarks/swebench/verified/opencode.yaml",
                        str(BENCHMARK / "sandbox_utils.yaml"),
                    ],
                    "policy_model_name": "test-model",
                    "policy_base_url": "http://policy.test/v1",
                    "policy_api_key": "fixture-key",
                    "sandbox": {"opensandbox": {"connection": {"domain": "sandbox.test", "api_key": "fixture-key"}}},
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    agent = config.swebench_verified_opencode_agent.responses_api_agents.opencode_agent
    assert agent.local_ripgrep_binary_path == "/scratch/gym/results/rg"


@pytest.mark.parametrize("batch, expected_members", [("core", 11), ("swe", 2)])
def test_recipes_resolve_without_local_pilot_files_or_credentials(
    monkeypatch, batch: str, expected_members: int
) -> None:
    """Resolve the real configs offline with synthetic credentials, preserving repeat policy."""
    monkeypatch.chdir(ROOT)
    parser = GlobalConfigDictParser()
    initial = OmegaConf.merge(
        GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
        {
            "config_paths": [
                str(BENCHMARK / f"batch_configs/{batch}.yaml"),
                str(BENCHMARK / "sandbox_utils.yaml"),
                str(BENCHMARK / "policy_model_override.yaml"),
            ],
            "nv_inference_api_key": "fixture-key",
            "sandbox": {"opensandbox": {"connection": {"domain": "sandbox.example", "api_key": "fixture-key"}}},
        },
    )
    config = parser.parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=initial, skip_load_from_cli=True, skip_load_from_dotenv=True, offline=True
        )
    )
    rollout = RolloutCollectionConfig.model_validate(
        {**OmegaConf.to_container(config, resolve=True), "input_jsonl_fpath": "unused", "output_jsonl_fpath": "unused"}
    )
    members = [
        server
        for server in parser.filter_for_server_instance_configs(config)
        if any(dataset.type == "benchmark" for dataset in server.datasets or [])
    ]
    assert len(members) == expected_members
    assert not any("swebench_pro" in server.name for server in members)
    assert config.model_endpoint_readiness_timeout_seconds == 1800
    assert rollout.num_samples_in_parallel == (512 if batch == "core" else 1024)
    # A run-level num_repeats replaces every dataset's own (#5042), so each member's count lives in its dataset only.
    assert "num_repeats" not in config
    sampling = config.policy_model.responses_api_models.vllm_model.sampling_overrides
    assert sampling.temperature == 1.0 and sampling.top_p == 0.95
    if batch == "swe":
        assert {server.name for server in members} == {
            "swebench_verified_opencode_agent_resources_server",
            "swebench_multilingual_opencode_agent_resources_server",
        }
        assert rollout.num_repeats_add_seed is False
        assert all(dataset.num_repeats == 3 for server in members for dataset in server.datasets)
    else:
        # APEX and LMArena repeat only in the batch, which sets their datasets' counts.
        counts = {server.name: {dataset.num_repeats for dataset in server.datasets} for server in members}
        assert counts["apex_shortlist_math_with_judge_simple_agent"] == {16}
        assert counts["lmarena_v2_benchmark_agent"] == {3}
        assert rollout.num_repeats_add_seed == {
            "apex_shortlist_math_with_judge_simple_agent": True,
            "lmarena_v2_benchmark_agent": True,
            "_default": False,
        }
        assert config.tau2_benchmark_agent.responses_api_agents.tau2.user_model_server.name == "gpt-5_2-2025-12-11"
        # Check the resolved consumer bindings, not just unused model definitions.
        reference = parser.parse(
            GlobalConfigDictParserConfig(
                initial_global_config_dict=OmegaConf.create(
                    {
                        "config_paths": [str(BENCHMARK / "eval_container_config.yaml")],
                        "nv_inference_api_key": "fixture-key",
                    }
                ),
                skip_load_from_cli=True,
                skip_load_from_dotenv=True,
                offline=True,
            )
        )
        reference.judge_model = OmegaConf.load(ROOT / "resources_servers/arena/configs/lmarena_v2.yaml").judge_model
        bindings = [
            (config.tau2_benchmark_agent.responses_api_agents.tau2.user_model_server, "gpt-5_2-2025-12-11"),
            (
                config.tau2_banking_knowledge_bm25_grep_artificial_analysis_agent.responses_api_agents.tau2.user_model_server,
                "gpt-5_4-mini-2026-03-17",
            ),
            (
                config.hle_equivalence_llm_judge_resources_server.resources_servers.equivalence_llm_judge.judge_model_server,
                "hle_benchmark_equivalence_judge_model",
            ),
            (
                config.aalcr_benchmark_resources_server.resources_servers.aalcr.judge_model_server,
                "Qwen3-235B-A22B-Instruct-2507-FP8",
            ),
            (
                config.omniscience_omniscience_resources_server.resources_servers.omniscience.judge_model_server,
                "genrm_model",
            ),
            (config.lmarena_v2_benchmark_resources_server.resources_servers.arena.judge_model_server, "judge_model"),
        ]
        for binding, reference_name in bindings:
            models = config[binding.name].responses_api_models
            expected_models = reference[reference_name].responses_api_models
            assert set(models) == set(expected_models)
            backend = next(iter(models))
            prefix = "openai_" if backend == "openai_model" else ""
            for field in ("model", "base_url"):
                assert models[backend][prefix + field] == expected_models[backend][prefix + field]
            assert models[backend][prefix + "api_key"] == "fixture-key"
        assert "aalcr_batch_judge" not in config
        # Inheritance renames HLE's shared model instead of launching a second judge server.
        assert "hle_benchmark_equivalence_judge_model" not in config
        assert "hle_batch_judge" not in reference
        for name in ("hle_batch_judge", "genrm_model"):
            model = config[name].responses_api_models.openai_model
            assert model.max_concurrent_requests == 32
            assert "reasoning_effort" not in model.get("extra_body", {})
        assert reference.genrm_model.responses_api_models.openai_model.max_concurrent_requests == 16
        banking = config["gpt-5_4-mini-2026-03-17"].responses_api_models.openai_model
        assert banking.extra_body == {"reasoning_effort": "medium"}
        assert "max_output_tokens" in reference["gpt-5_4-mini-2026-03-17"].responses_api_models.openai_model.extra_body
        # GPT-4o's structured verdict must match the labels consumed by the scorer.
        hle = config.hle_equivalence_llm_judge_resources_server.resources_servers.equivalence_llm_judge
        hle_reference = OmegaConf.load(ROOT / BENCHMARK / "benchmark_configs/hle_no_tools.yaml")
        hle_reference = (
            hle_reference.hle_benchmark_equivalence_llm_judge_resources_server.resources_servers.equivalence_llm_judge
        )
        for field in (
            "judge_responses_create_params",
            "judge_equal_label",
            "judge_not_equal_label",
            "response_extract_regex",
            "msg_extraction_failure",
        ):
            assert hle[field] == hle_reference[field]
        assert hle.judge_endpoint_max_concurrency == 32
        assert hle_reference.judge_endpoint_max_concurrency == 64
        assert hle_reference.response_extract_regex is not None
        omniscience = config.omniscience_omniscience_resources_server.resources_servers.omniscience
        omniscience_reference = reference.omniscience_omniscience_resources_server.resources_servers.omniscience
        assert omniscience.judge_responses_create_params == omniscience_reference.judge_responses_create_params
        assert omniscience.judge_responses_create_params.max_output_tokens == 2048
        arena = config.lmarena_v2_benchmark_resources_server.resources_servers.arena
        arena_reference = OmegaConf.load(ROOT / "resources_servers/arena/configs/lmarena_v2.yaml")
        assert (
            arena.max_rollout_failure_rate
            == arena_reference.lmarena_v2.resources_servers.arena.max_rollout_failure_rate
        )
        assert arena.max_rollout_failure_rate == 0.01


@pytest.mark.parametrize("existing_defaults", [False, True])
def test_lmarena_preparation_keeps_generation_defaults_on_its_rows(
    monkeypatch, tmp_path, existing_defaults: bool
) -> None:
    """The prepared artifact carries LMArena's defaults without changing its prompts or scoring data."""
    source_row = {
        "question_id": "fixture-question",
        "baseline_answer": "fixture-baseline",
        "responses_create_params": {"input": [{"role": "user", "content": "fixture-prompt"}]},
    }
    if existing_defaults:
        source_row["responses_create_params"].update(temperature=0.5, top_p=0.5, max_output_tokens=65536, stream=True)
    source = tmp_path / "registry.jsonl"
    source.write_text(json.dumps(source_row) + "\n")
    data_dir = tmp_path / "data"
    output = data_dir / "lmarena_v2_validation.jsonl"
    data_dir.mkdir()
    # Forced preparation must refresh an old cached file at the same path.
    output.write_text(json.dumps(source_row) + "\n")
    monkeypatch.setattr(lmarena_prepare, "DATA_DIR", data_dir)
    monkeypatch.setattr(lmarena_prepare, "OUTPUT_FPATH", output)
    monkeypatch.setattr(
        lmarena_prepare, "download_jsonl_dataset", lambda config: shutil.copyfile(source, config.output_fpath)
    )

    assert lmarena_prepare.prepare() == output
    prepared = json.loads(output.read_text())
    assert prepared == {
        **source_row,
        "responses_create_params": {
            "input": source_row["responses_create_params"]["input"],
            "temperature": 1.0,
            "top_p": 0.95,
            "max_output_tokens": 16384,
            "stream": False,
        },
    }
    assert json.loads(source.read_text()) == source_row


_LMARENA_CURRENT_ROW = {"responses_create_params": {"input": [], **lmarena_prepare.GENERATION_DEFAULTS}}


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        ([_LMARENA_CURRENT_ROW, _LMARENA_CURRENT_ROW], True),
        ([{"responses_create_params": {"input": []}}], False),
        ([_LMARENA_CURRENT_ROW, {"responses_create_params": {"input": [], "max_output_tokens": 65536}}], False),
        ([{"question_id": "row without request parameters"}], False),
        (["{not json"], False),
        ([], False),
    ],
    ids=["current", "older-rows", "one-divergent-row", "no-request-parameters", "malformed", "empty"],
)
def test_cached_lmarena_rows_are_current_only_when_every_row_has_the_defaults(
    tmp_path: Path, lines: list, expected: bool
) -> None:
    cached = tmp_path / "lmarena_v2_validation.jsonl"
    cached.write_text("".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))

    assert lmarena_prepare.is_prepared_data_current(cached) is expected


@pytest.mark.parametrize("config_path", [BENCHMARK / "core_text.yaml", BENCHMARK / "batch_configs/core.yaml"])
def test_core_suite_preserves_each_members_request_settings(monkeypatch, config_path: Path) -> None:
    """Composing the suite must preserve GPQA's budget and LMArena's row-local settings."""
    monkeypatch.chdir(ROOT)
    parser = GlobalConfigDictParser()
    config = parser.parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                {"config_paths": [str(config_path)], "nv_inference_api_key": "fixture-key"},
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    gpqa_params = {"input": "fixture-gpqa", "temperature": 0.7, "top_p": 0.9, "max_output_tokens": 65536}
    lmarena_params = {
        "input": "fixture-arena",
        "temperature": 1.0,
        "top_p": 0.95,
        "max_output_tokens": 16384,
        "stream": False,
    }
    raw_rows = [
        {"agent_ref": {"name": "gpqa_mcqa_simple_agent"}, "responses_create_params": gpqa_params.copy()},
        {"agent_ref": {"name": "lmarena_v2_benchmark_agent"}, "responses_create_params": lmarena_params.copy()},
    ]
    rows = RolloutCollectionHelper._preprocess_raw_rows(
        [(index, json.dumps(row), row) for index, row in enumerate(raw_rows)],
        RolloutCollectionConfig(
            input_jsonl_fpath="unused",
            output_jsonl_fpath="unused",
            responses_create_params=OmegaConf.to_container(
                OmegaConf.create(config.get("responses_create_params", {})), resolve=True
            ),
        ),
    )

    assert rows[0]["responses_create_params"] == gpqa_params
    assert rows[1]["responses_create_params"] == lmarena_params
    dataset = config.lmarena_v2_benchmark_agent.responses_api_agents.simple_agent.datasets[0]
    assert dataset.jsonl_fpath == "benchmarks/lmarena_v2/data/lmarena_v2_validation.jsonl"
    assert dataset.prepare_script == "benchmarks/lmarena_v2/prepare.py"
    manifest = OmegaConf.load(ROOT / "benchmarks/lmarena_v2/manifest.yaml")
    assert manifest.datasets[0].jsonl_fpath == dataset.jsonl_fpath
    assert config.lmarena_v2_benchmark_agent.responses_api_agents.simple_agent.max_steps == 1


def test_shared_model_endpoints_only_define_model_connections() -> None:
    """Sharing auxiliary models must not pull build-only settings or benchmarks into a run."""
    shared = OmegaConf.load(ROOT / BENCHMARK / "shared_model_endpoints.yaml")
    expected_models = {
        "gpt-5_2-2025-12-11": ("openai_model", "openai/openai/gpt-5.2"),
        "gpt-5_4-mini-2026-03-17": ("openai_model", "azure/openai/gpt-5.4-mini"),
        "Qwen3-235B-A22B-Instruct-2507-FP8": ("vllm_model", "nvidia/qwen/qwen-235b"),
        "hle_benchmark_equivalence_judge_model": ("openai_model", "openai/openai/gpt-5.6-luna"),
        "genrm_model": ("openai_model", "gcp/google/gemini-3-flash-preview"),
    }
    assert set(shared) == set(expected_models)
    for name, (backend, model) in expected_models.items():
        prefix = "openai_" if backend == "openai_model" else ""
        assert OmegaConf.to_container(shared[name], resolve=False) == {
            "responses_api_models": {
                backend: {
                    "entrypoint": "app.py",
                    f"{prefix}model": model,
                    f"{prefix}base_url": "https://inference-api.nvidia.com/v1",
                    f"{prefix}api_key": "${nv_inference_api_key}",
                }
            }
        }


def test_shared_container_config_with_core_suite_covers_both_batches(monkeypatch) -> None:
    """Existing build settings plus the core suite cover both recipes without a new inventory."""
    monkeypatch.chdir(ROOT)
    parser = GlobalConfigDictParser()
    components = {}
    paths_by_recipe = {
        "core": [str(BENCHMARK / "batch_configs/core.yaml")],
        "swe": [str(BENCHMARK / "batch_configs/swe.yaml")],
        "container": [str(BENCHMARK / "core_text.yaml"), str(BENCHMARK / "eval_container_config.yaml")],
    }
    for recipe, paths in paths_by_recipe.items():
        config = parser.parse(
            GlobalConfigDictParserConfig(
                initial_global_config_dict=OmegaConf.merge(
                    GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                    {
                        "config_paths": paths,
                        "nv_inference_api_key": "fixture-key",
                    },
                ),
                skip_load_from_cli=True,
                skip_load_from_dotenv=True,
                offline=True,
            )
        )
        components[recipe] = {
            (server.SERVER_TYPE, next(iter(getattr(server, server.SERVER_TYPE))))
            for server in parser.filter_for_server_instance_configs(config)
        }
        if recipe == "container":
            # Build-time interpolation must work without an endpoint or credentials.
            OmegaConf.to_container(config, resolve=True)
    assert components["core"] | components["swe"] <= components["container"]
    assert len(components["core"] | components["swe"]) == 19


@pytest.mark.parametrize("extra_configs", [[], ["extra with spaces.yaml", "literal $(touch INJECTED).yaml"]])
@pytest.mark.parametrize("skip_prepare", ["0", "1"])
def test_container_builder_forwards_configs_to_prepare_and_setup(checkout, extra_configs, skip_prepare: str) -> None:
    """Builds preserve config arguments and install dependencies without starting servers."""
    root, env = checkout
    env.update(
        INPUT_CONTAINER="base.sqsh",
        OUTPUT_CONTAINER=str(root / "built.sqsh"),
        MOUNTS="",
        GYM_CONFIG="base with spaces.yaml",
        SKIP_PREPARE=skip_prepare,
    )
    extras = [arg for path in extra_configs for arg in ("--config", path)]
    # Capture the actual generated container script without allocating nodes or building an image.
    capture = 'srun() { cat > "$CAPTURE/build-command"; touch "$OUTPUT_CONTAINER.partial"; }\n'
    result = run_shell(capture + shlex.join(["source", str(BUILDER), *extras]), root, env)
    assert result.returncode == 0, result.stderr
    # Execute that script with system changes stubbed; only Gym argument recording has effects.
    stubs = "\n".join(
        f"{command}() {{ :; }}" for command in ("source", "cd", "uv", "git", "apt-get", "python3", "mkdir", "rm")
    )
    # SciCode's test data must exist after the download, so this stub leaves it where the build checks for it.
    (root / "benchmarks/scicode/data").mkdir(parents=True, exist_ok=True)
    stubs += "\ngdown() { printf data > benchmarks/scicode/data/test_data.h5; }"
    stubs += '\ngym() { printf "%s\\0" "$@" > "$CAPTURE/$2-args"; }\n'
    result = run_shell(stubs + (root / "build-command").read_text(), root, env)
    assert result.returncode == 0, result.stderr
    configs = [*extras, "--config", env["GYM_CONFIG"]]
    assert read_args(root / "prefetch-args") == [
        "env",
        "prefetch",
        *configs,
        "++uv_venv_dir=/opt/uv_venvs",
    ]
    assert not (root / "start-args").exists()
    if skip_prepare == "0":
        assert read_args(root / "prepare-args") == ["eval", "prepare", "+num_prepare_benchmark_processes=4", *configs]
    else:
        assert not (root / "prepare-args").exists()
    assert not (root / "INJECTED").exists()


@pytest.mark.parametrize("existing_checkout", [False, True])
def test_container_builder_uses_fetched_revision_and_preserves_config(checkout, existing_checkout: bool) -> None:
    """Rebuilding an image fetches updated source without deleting its mounted configuration."""
    root, env = checkout
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.com",
        INPUT_CONTAINER="base.sqsh",
        OUTPUT_CONTAINER=str(root / "built.sqsh"),
        MOUNTS="",
        GYM_CONFIG="base.yaml",
        SKIP_PREPARE="1",
        SKIP_SCICODE_DATA="1",
        NEMO_GYM_GIT_REF="main",
    )

    def git(cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()

    upstream = root / "upstream with spaces"
    upstream.mkdir()
    git(upstream, "init", "-b", "main")
    (upstream / "source.txt").write_text("original")
    git(upstream, "add", "source.txt")
    git(upstream, "commit", "-m", "Initial source")
    container_opt = root / "opt"
    container_opt.mkdir()
    gym_dir = container_opt / "Gym"
    if existing_checkout:
        git(container_opt, "clone", str(upstream), str(gym_dir))
        # The requested source repository may also differ from the base image's remote.
        git(gym_dir, "remote", "set-url", "origin", str(root / "previous-remote"))
    else:
        gym_dir.mkdir()
    (gym_dir / "env.yaml").write_text("mounted: true\n")
    env["NEMO_GYM_GIT_URL"] = str(upstream)

    capture = 'srun() { cat > "$CAPTURE/build-command"; touch "$OUTPUT_CONTAINER.partial"; }\n'
    result = run_shell(capture + shlex.join(["source", str(BUILDER)]), root, env)
    assert result.returncode == 0, result.stderr
    # Exercise real Git and filesystem operations, but no installs or system changes.
    stubs = "\n".join(f"{command}() {{ :; }}" for command in ("source", "uv", "apt-get", "python3", "rm", "gym"))
    stubs += '\ncd() { if [[ "$1" == /opt ]]; then builtin cd "$CAPTURE/opt"; else builtin cd "$@"; fi; }\n'
    stubs += "gdown() { return 1; }\n"
    command = stubs + (root / "build-command").read_text()

    for version in ("updated", "updated again"):
        (upstream / "source.txt").write_text(version)
        git(upstream, "commit", "-am", version)
        result = run_shell(command, root, env)
        assert result.returncode == 0, result.stderr
        assert git(gym_dir, "rev-parse", "HEAD") == git(upstream, "rev-parse", "HEAD")
        assert git(gym_dir, "remote", "get-url", "origin") == str(upstream)
        assert (gym_dir / "source.txt").read_text() == version
        assert (gym_dir / "env.yaml").read_text() == "mounted: true\n"


@pytest.mark.parametrize("args", [["--config"], ["--unexpected", "config.yaml"]])
def test_container_builder_rejects_invalid_config_arguments(checkout, args: list[str]) -> None:
    """Malformed extra configs fail before launching a build or touching existing output."""
    root, env = checkout
    env.update(
        INPUT_CONTAINER="base.sqsh", OUTPUT_CONTAINER=str(root / "built.sqsh"), MOUNTS="", GYM_CONFIG="base.yaml"
    )
    output = root / "built.sqsh"
    output.write_text("existing image")
    result = run_shell(shlex.join(["bash", str(BUILDER), *args]), root, env)
    assert result.returncode == 2
    assert "Usage:" in result.stderr
    assert output.read_text() == "existing image"


@pytest.mark.parametrize(
    ("gdown", "skip", "builds"),
    [
        ("gdown() { return 1; }", "0", False),
        ("gdown() { return 1; }", "1", True),
        ("gdown() { :; }", "0", False),  # exits 0 but leaves no test_data.h5
        ("gdown() { :; }", "1", True),
        ("gdown() { printf data > benchmarks/scicode/data/test_data.h5; }", "0", True),
    ],
)
def test_container_builder_fails_on_missing_scicode_data_unless_skipped(
    checkout, gdown: str, skip: str, builds: bool
) -> None:
    """A SciCode data download that fails, or leaves no test_data.h5, fails the build; SKIP_SCICODE_DATA=1 opts out."""
    root, env = checkout
    env.update(
        INPUT_CONTAINER="base.sqsh",
        OUTPUT_CONTAINER=str(root / "built.sqsh"),
        MOUNTS="",
        GYM_CONFIG="base.yaml",
        SKIP_PREPARE="1",
        SKIP_SCICODE_DATA=skip,
    )
    (root / "benchmarks/scicode/data").mkdir(parents=True, exist_ok=True)
    capture = 'srun() { cat > "$CAPTURE/build-command"; touch "$OUTPUT_CONTAINER.partial"; }\n'
    result = run_shell(capture + shlex.join(["source", str(BUILDER)]), root, env)
    assert result.returncode == 0, result.stderr
    # The generated script is what runs in the container: execute it, with the system changes stubbed.
    stubs = "\n".join(
        f"{command}() {{ :; }}" for command in ("source", "cd", "uv", "git", "apt-get", "python3", "mkdir", "rm")
    )
    stubs += f"\n{gdown}\ngym() {{ :; }}\n"

    result = run_shell(stubs + (root / "build-command").read_text(), root, env)

    assert (result.returncode == 0) is builds, result.stderr
    if not builds:
        assert "SKIP_SCICODE_DATA=1" in result.stderr
