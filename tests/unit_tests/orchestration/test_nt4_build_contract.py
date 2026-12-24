# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.orchestration.build_containers import BuildContainerConfig


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "benchmarks/nemotron_3.5_super"


def test_dfw_rl_build_uses_cuda13_and_refit_runtime_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PWD", str(ROOT))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            f"+config_paths=[{BENCHMARK / 'build_container_configs/nemo_rl_nt4_dfw.yaml'}]",
            "++input_container_fpath=/tmp/base.sqsh",
            "++output_container_fpath=/tmp/rebuilt.sqsh",
        ],
    )
    config = GlobalConfigDictParser().parse(GlobalConfigDictParserConfig(skip_load_from_dotenv=True))
    resolved = BuildContainerConfig.model_validate(config)
    assert resolved.vllm.torch_backend == "cu130"
    assert {"torch==2.13.0", "nvidia-nccl-cu13==2.32.6", "nccl4py==0.5.0"} <= set(resolved.vllm.dependency_overrides)
    assert resolved.vllm.branch == "bxyu/v0.32.0-nt4-h100"
    assert resolved.flashinfer.branch == "bxyu/v0.7.0.post1-nt4-h100"
    assert not resolved.skip_container_copy


def test_nt4_build_recipe_inherits_sources_and_preserves_runtime_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PWD", str(ROOT))
    monkeypatch.setattr(
        sys, "argv", ["test", f"+config_paths=[{BENCHMARK / 'build_container_configs/nemotron_4_super.yaml'}]"]
    )
    config = GlobalConfigDictParser().parse(GlobalConfigDictParserConfig(skip_load_from_dotenv=True))
    resolved = BuildContainerConfig.model_validate(config)
    contract = json.loads((BENCHMARK / "nt4_port/build_contract.json").read_text())
    sources = {
        "gym": ("https://github.com/NVIDIA-NeMo/Gym", "bxyu/harness-benchmark-agnostic"),
        "vllm": ("https://github.com/bxyu-nvidia/vllm.git", "bxyu/v0.32.0-nt4-optim"),
        "flashinfer": ("https://github.com/bxyu-nvidia/flashinfer", "bxyu/v0.7.0.post1-nt4-optim"),
        "vllm_router": ("https://github.com/bxyu-nvidia/router", "bxyu/nemo-rl-pd"),
        "mooncake": ("https://github.com/bxyu-nvidia/Mooncake.git", "bxyu/v0.3.13.post1-rl"),
    }
    for name, (repo, branch) in sources.items():
        stage = getattr(resolved, name)
        assert stage is not None
        assert stage.repo == repo
        assert stage.branch == branch
        assert stage.commit is None
    assert resolved.vllm.precompiled_wheel_commit == contract["native_wheel"]["ref"]
    assert resolved.vllm.precompiled_wheel_sha == contract["native_wheel"]["commit"]
    assert resolved.vllm.dependency_overrides == contract["runtime_requirements"]
    assert resolved.vllm.dependency_excludes == ["flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache"]
    assert resolved.flashinfer.invalidate_modules == ["trtllm_gen_routing", "fused_moe_trtllm_sm100*"]
    assert resolved.warmup is not None and resolved.run is not None
    assert resolved.slurm["account"] == "nemotron_n4_post"


def test_runtime_contract_rejects_package_drift_before_importing_gpu_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = importlib.util.spec_from_file_location("nt4_contract", BENCHMARK / "nt4_port/check_build_contract.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: "2.14.0")
    with pytest.raises(RuntimeError, match="Expected torch==2.13.0, installed 2.14.0"):
        module.check_runtime({"runtime_requirements": ["torch==2.13.0"], "installed_requirements": []})


@pytest.mark.parametrize("checkpoint_override", [None, "/mounted/checkpoint with spaces"])
def test_nt4_serving_recipe_uses_aga_and_one_checkpoint(
    monkeypatch: pytest.MonkeyPatch, checkpoint_override: str | None
) -> None:
    """AGA's run-only model override must not silently serve Super 3.5 after NT4 warmup."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PWD", str(ROOT))
    argv = ["test", f"+config_paths=[{BENCHMARK / 'build_container_configs/nemotron_4_super.yaml'}]"]
    if checkpoint_override:
        argv.append(f"++shared_run_warmup_env_vars.MODEL={checkpoint_override}")
    monkeypatch.setattr(sys, "argv", argv)
    config = GlobalConfigDictParser().parse(GlobalConfigDictParserConfig(skip_load_from_dotenv=True))
    resolved = BuildContainerConfig.model_validate(config)
    expected = checkpoint_override or (
        "/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_post/users/guyueh/sft-runs/"
        "nt4-super-sa-576n-20261120T071714Z-2026428/checkpoints/step_30000_hf"
    )
    assert resolved.warmup.env["MODEL"] == resolved.run.env["MODEL"] == expected
    assert resolved.slurm["account"] == resolved.slurm_run["account"] == "nemotron_n4_post"
    for stage in (resolved.warmup, resolved.run):
        assert stage.env["VLLM_CONFIG"].endswith("/nemotron_4_super.sh")
        assert stage.env["VLLM_PREFILL_ENGINES_PER_NODE"] == 4
        assert stage.env["ENABLE_MOONCAKE"] == stage.env["ENABLE_MOONCAKE_DISK_OFFLOAD"] == 1
        assert stage.env["VLLM_DECODE_ENGINES_PER_NODE"] == 1
        assert stage.env["VLLM_PD_DEPLOYMENT_MODE"] == "independent"
        assert stage.env["ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE"] == 1
        assert stage.env["NUM_NODES"] == stage.env["SEGMENT"] == 4
        assert stage.env["NUM_PREFILL_NODES"] == stage.env["NUM_DECODE_NODES"] == 2
    assert "++num_samples_in_parallel=512" in resolved.run.args
    assert "++swebench_verified_opencode_agent.responses_api_agents.opencode_agent.timeout=10800" in resolved.run.args


def _serving_arrays(script: Path, speculative_tokens: str) -> dict[str, list[str]]:
    """Evaluate actual shell arrays with argument boundaries intact, without launching services."""
    code = "import json,sys; print(json.dumps(sys.argv[1:]))"
    shell = f"source {shlex.quote(str(script))}\n"
    for array in ("VLLM_COMMON_ARGS", "VLLM_PREFILL_ARGS", "VLLM_DECODE_ARGS", "GYM_MODEL_PARAMS"):
        shell += f'{shlex.quote(sys.executable)} -c {shlex.quote(code)} "${{{array}[@]}}"\n'
    shell += 'printf \'["%s","%s","%s"]\\n\' "$VLLM_USE_RUST_FRONTEND" "$VLLM_SSM_CONV_STATE_LAYOUT" "$VLLM_MAMBA_EVICT_ON_DIRECT_DESCENDANT"\n'
    output = subprocess.run(
        ["bash", "--noprofile", "--norc", "-euc", shell],
        env={"PATH": os.defpath, "MODEL": "/test/model", "NUM_SPECULATIVE_TOKENS": speculative_tokens},
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return dict(
        zip(
            ("common", "prefill", "decode", "sampling", "env"),
            map(json.loads, output.stdout.splitlines()),
            strict=True,
        )
    )


@pytest.mark.parametrize("speculative_tokens", ["7", "3"])
def test_nt4_script_uses_builtin_parsers_and_matching_speculation(speculative_tokens: str) -> None:
    """Both roles use the requested MTP width while prefill suppresses drafting."""
    directory = BENCHMARK / "vllm_configs"
    nt4 = _serving_arrays(directory / "nemotron_4_super.sh", speculative_tokens)
    loader_index = nt4["common"].index("--model-loader-extra-config") + 1
    assert json.loads(nt4["common"][loader_index]) == {"enable_multithread_load": False}
    common = nt4["common"]
    for flag, value in {
        "--chat-template": "/test/model/chat_template.jinja",
        "--reasoning-parser": "nemotron4",
        "--tool-call-parser": "nemotron4_tool",
        "--mamba-ssm-cache-dtype": "float32",
        "--block-size": "128",
        "--prefix-match-unit": "128",
    }.items():
        assert common[common.index(flag) + 1] == value
    assert "--reasoning-parser-plugin" not in common and "--tool-parser-plugin" not in common
    assert nt4["env"] == ["1", "DS", "1"]
    for role in ("prefill", "decode"):
        args = nt4[role]
        speculation = json.loads(args[args.index("--speculative-config") + 1])
        expected = {
            "method": "mtp",
            "num_speculative_tokens": int(speculative_tokens),
            "rejection_sample_method": "standard",
        }
        if role == "prefill":
            expected["num_speculative_tokens_per_batch_size"] = [[1, 1024, 0]]
        assert speculation == expected
