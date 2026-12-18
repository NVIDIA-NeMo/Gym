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
"""Versioned flat-row configuration and private judge input isolation."""

from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from responses_api_agents.saas_bench_agent.v11_app import SaasV11Agent
from responses_api_agents.saas_bench_agent.v11_runner import SaasV11Config


def configuration(tmp_path, **values):
    return SaasV11Config(
        host="127.0.0.1",
        port=1234,
        entrypoint="app.py",
        name="v11",
        source_root=str(tmp_path / "source"),
        cache_root=str(tmp_path / "cache"),
        output_root=str(tmp_path / "episodes"),
        app_images_dir=str(tmp_path / "images"),
        enroot_helper_dir=str(tmp_path / "helpers"),
        model_name="policy",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        **values,
    )


@pytest.mark.parametrize("purpose", ["evaluation", "grpo"])
@pytest.mark.parametrize(
    "profile,context,output", [("teammate", 65536, 4096), ("legacy", 65536, 16384), ("experimental", 131072, 32768)]
)
def test_four_profiles_choose_actor_budgets_and_worker_contract(tmp_path, purpose, profile, context, output):
    options = {"purpose": purpose, "token_profile": profile}
    if purpose == "grpo":
        options.update(
            training_capture_root=str(tmp_path / "capture"),
        )
    config = configuration(tmp_path, **options)
    assert (config.context_tokens, config.output_tokens) == (context, output)
    agent = SaasV11Agent(config=config, server_client=MagicMock(spec=ServerClient))
    assert agent._harness_version() == "opencode-browser-use-mcp-2.0.0"
    assert agent._worker_module() == "responses_api_agents.saas_bench_agent.v11_worker"
    visible = agent._worker_config(config.model_dump())
    assert not set(visible) & {
        "llm_rubric_manifest",
        "llm_judge_config_path",
        "llm_judge_secret_file",
        "training_capture_root",
    }
    assert visible["training_reward_mode"] == ("llm_judge" if purpose == "grpo" else "native")
    assert not visible["opencode_compaction_auto"] and not visible["opencode_compaction_prune"]
    env = agent._worker_environment(
        {
            "NVIDIA_API_KEY": "private-judge-key",
            "HF_TOKEN": "private-model-token",
            "PATH": "/bin",
            "PMI_FD": "17",
            "PMIX_SERVER_URI2": "stale-trainer-uri",
            "SLURM_MPI_TYPE": "pmix",
        }
    )
    if purpose == "grpo":
        assert "NVIDIA_API_KEY" not in env and "HF_TOKEN" not in env
    assert env["SAAS_NRT_ENROOT"] == "1"
    assert "OPENSANDBOX_API_KEY" not in env
    assert "PMI_FD" not in env and "PMIX_SERVER_URI2" not in env
    assert env["SLURM_MPI_TYPE"] == "none"


def test_profile_mismatch_and_missing_grpo_inputs_fail_before_apps(tmp_path):
    with pytest.raises(ValueError, match="named actor profile"):
        configuration(tmp_path, token_profile="experimental", context_tokens=65536)
    with pytest.raises(ValueError, match="capture storage"):
        configuration(tmp_path, purpose="grpo")


@pytest.mark.parametrize("missing", ["JUDGE_MODEL", "JUDGE_BASE_URL", "JUDGE_API_KEY"])
def test_each_judge_setting_is_required_before_episode_admission(tmp_path, monkeypatch, missing):
    from responses_api_agents.saas_bench_agent import v11_runner

    source, images = tmp_path / "source", tmp_path / "images"
    source.mkdir()
    images.mkdir()
    monkeypatch.setattr(v11_runner, "check_bundle", lambda _: {"image_dir": str(images)})
    monkeypatch.setattr(v11_runner, "configure_cache", lambda _: None)
    monkeypatch.setattr(v11_runner.shutil, "which", lambda _: "/opencode")
    for name in ["JUDGE_MODEL", "JUDGE_BASE_URL", "JUDGE_API_KEY"]:
        monkeypatch.setenv(name, "configured")
    monkeypatch.setenv(missing, "   ")
    agent = SaasV11Agent(config=configuration(tmp_path), server_client=MagicMock(spec=ServerClient))
    with pytest.raises(ValueError, match="JUDGE_MODEL, JUDGE_BASE_URL and JUDGE_API_KEY"):
        agent._prepare_runtime()
    assert not agent._prepared


@pytest.mark.parametrize("fault", ["images", "opencode"])
def test_runtime_admission_rejects_wrong_images_and_missing_opencode(tmp_path, monkeypatch, fault):
    from responses_api_agents.saas_bench_agent import v11_runner

    for name in ["source", "images", "other-images"]:
        (tmp_path / name).mkdir()
    monkeypatch.setattr(v11_runner, "configure_cache", lambda _: None)
    admitted = tmp_path / ("other-images" if fault == "images" else "images")
    monkeypatch.setattr(v11_runner, "check_bundle", lambda _: {"image_dir": str(admitted)})
    monkeypatch.setattr(v11_runner.shutil, "which", lambda _: None if fault == "opencode" else "/opencode")
    agent = SaasV11Agent(config=configuration(tmp_path), server_client=MagicMock(spec=ServerClient))
    with pytest.raises(ValueError, match="Configured app images" if fault == "images" else "OpenCode"):
        agent._prepare_runtime()
    assert not agent._prepared


def test_enroot_is_bound_before_cache_configuration_and_worker_browser_bindings(tmp_path, monkeypatch):
    from responses_api_agents.saas_bench_agent import v11_runner

    for name in ["source", "images"]:
        (tmp_path / name).mkdir()
    observations = []

    def cache(_):
        import os

        observations.append(
            [os.environ[name] for name in ["SAAS_NRT_ENROOT", "SAAS_ENROOT_RUNTIME_DIR", "SAAS_ENROOT_PLATFORM_ROOT"]]
        )

    for name in ["SAAS_NRT_ENROOT", "SAAS_ENROOT_RUNTIME_DIR", "SAAS_ENROOT_PLATFORM_ROOT"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(v11_runner, "configure_cache", cache)
    monkeypatch.setattr(v11_runner, "check_bundle", lambda _: {"image_dir": str(tmp_path / "images")})
    monkeypatch.setattr(v11_runner.shutil, "which", lambda _: "/opencode")
    for name in ["JUDGE_MODEL", "JUDGE_BASE_URL", "JUDGE_API_KEY"]:
        monkeypatch.setenv(name, "configured")
    config = configuration(tmp_path, browser_libs_dir="/browser-libs", playwright_browsers_path="/playwright")
    agent = SaasV11Agent(config=config, server_client=MagicMock(spec=ServerClient))
    agent._prepare_runtime()
    assert observations == [["1", str(tmp_path / "helpers"), "/raid/enroot"]]
    environment = agent._worker_environment({"LD_LIBRARY_PATH": "/old"})
    assert environment["LD_LIBRARY_PATH"] == "/browser-libs:/old"
    assert environment["PLAYWRIGHT_BROWSERS_PATH"] == "/playwright"
    assert environment["SAAS_ENROOT_IMAGE_DIR"] == str(tmp_path / "images")
