# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.orchestration.build_containers import BuildContainerConfig


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "benchmarks/nemotron_3.5_super"


def test_nt4_build_overlay_matches_frozen_sources_and_cannot_start_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PWD", str(ROOT))
    monkeypatch.setattr(
        sys, "argv", ["test", f"+config_paths=[{BENCHMARK / 'build_container_configs/nt4_build_contract.yaml'}]"]
    )
    config = GlobalConfigDictParser().parse(GlobalConfigDictParserConfig(skip_load_from_dotenv=True))
    resolved = BuildContainerConfig.model_validate(config)
    contract = json.loads((BENCHMARK / "nt4_port/build_contract.json").read_text())
    for name, source in contract["sources"].items():
        stage = getattr(resolved, name)
        assert stage.repo == source["repo"]
        assert stage.branch == source["branch"]
        assert stage.commit == source["commit"]
    assert resolved.vllm.precompiled_wheel_sha == contract["native_wheel"]["commit"]
    assert resolved.vllm.dependency_overrides == contract["runtime_requirements"]
    assert resolved.warmup is None and resolved.run is None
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
