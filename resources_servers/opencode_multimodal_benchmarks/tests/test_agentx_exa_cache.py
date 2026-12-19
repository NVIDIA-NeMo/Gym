# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import count

import pytest


@pytest.mark.parametrize("preset", ["config", "training"])
@pytest.mark.parametrize("mode", ["cache", "no_cache", "override"])
def test_cache_overlay_keeps_filter_and_training_settings(tmp_path, monkeypatch, preset, mode):
    from pathlib import Path

    from omegaconf import OmegaConf

    from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig

    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("AGENTX_EXA_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("EXA_API_KEY", "test-secret")
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "test-only")
    monkeypatch.setenv("OPENSANDBOX_DOMAIN", "https://sandbox.invalid")
    monkeypatch.setattr("nemo_gym.config.global_config.gethostbyname", lambda _: "192.0.2.20")
    ports = count(12000)
    monkeypatch.setattr("nemo_gym.config.global_config._find_open_port_using_range", lambda **_: next(ports))
    paths = [
        str(root / "responses_api_models/vllm_model/configs/vllm_model_for_training.yaml"),
        str(root / f"benchmarks/opencode_multimodal_benchmarks/agentx/{preset}.yaml"),
    ]
    if mode != "no_cache":
        paths.append(str(root / "benchmarks/opencode_multimodal_benchmarks/agentx/search_cache.yaml"))
    if mode == "override":
        override = tmp_path / "host.yaml"
        override.write_text("web_cache:\n  resources_servers:\n    opencode_search:\n      host: 192.0.2.21\n")
        paths.append(str(override))
    merged = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": paths,
                    "opencode_web_cache_plugin": (
                        root / "responses_api_agents/opencode_sandboxed_agent/plugins/nemo_gym_web_guard.js"
                    )
                    .read_text()
                    .replace("${", r"\${"),
                    "policy_model_name": "test-model",
                    "policy_base_url": "http://localhost:9999/v1",
                    "policy_api_key": "test",
                    "visual_agent": {
                        "responses_api_agents": {"opencode_agent": {"sandbox_config": {"image": "test-image"}}}
                    },
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            skip_exporters=True,
        )
    )
    config = OmegaConf.to_container(merged, resolve=True)
    agent = config["visual_agent"]["responses_api_agents"]["opencode_agent"]
    resource = config["opencode_multimodal_benchmarks"]["resources_servers"]["opencode_multimodal_benchmarks"]
    assert config["head_server"]["host"] == agent["host"] == "127.0.0.1"
    assert config["visual_environment"]["environment_servers"]["single_agent_turn"]["host"] == "127.0.0.1"
    assert config["policy_model"]["responses_api_models"]["vllm_model"]["host"] == "192.0.2.20"
    if mode == "no_cache":
        assert resource["host"] == "127.0.0.1"
        assert "exa_cache_root" not in resource
        return
    verifier = resource
    assert verifier["host"] == "127.0.0.1"
    resource = config["web_cache"]["resources_servers"]["opencode_search"]
    assert resource["host"] == ("192.0.2.21" if mode == "override" else "192.0.2.20")
    assert resource["port"] >= 12000
    assert agent["plugins"] == [
        "/opt/nemo-gym/web-filter.mjs",
        "/opt/nemo-gym/opencode-web-cache.mjs",
    ]
    assert all(p in agent["sandbox_config"]["files"] for p in agent["plugins"])
    assert (
        agent["sandbox_config"]["files"]["/opt/nemo-gym/opencode-web-cache.mjs"]
        == (root / "responses_api_agents/opencode_sandboxed_agent/plugins/nemo_gym_web_guard.js").read_text()
    )
    assert "/opt/nemo-gym/web-filter.json" in agent["sandbox_config"]["files"]
    assert (
        agent["sandbox_config"]["env"]["NEMO_GYM_EXA_BASE_URL"] == f"http://{resource['host']}:{resource['port']}/mcp"
    )
    assert "AGENTX_WEBFETCH_CACHE_URL" not in agent["sandbox_config"]["env"]
    assert agent["sandbox_config"]["env"]["EXA_API_KEY"] == "test-secret"
    assert verifier["entrypoint"] == ("agentx_tool_rewards.py" if preset == "training" else "agentx.py")
    assert agent["opencode_config"]["permission"]["websearch"] == "allow"


def test_existing_web_tools_plugin_and_agentx_filter(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    from pathlib import Path

    import yaml

    runtime = os.environ.get("GYM_TEST_JS_RUNTIME") or shutil.which("bun") or shutil.which("node")
    if not runtime:
        pytest.skip("JavaScript runtime required")
    root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load((root / "benchmarks/opencode_multimodal_benchmarks/agentx/web_filter.yaml").read_text())
    for path, content in config["visual_agent"]["responses_api_agents"]["opencode_agent"]["sandbox_config"][
        "files"
    ].items():
        (tmp_path / Path(path).name).write_text(content)
    (tmp_path / "web-tools.mjs").write_text(
        (root / "responses_api_agents/opencode_sandboxed_agent/plugins/nemo_gym_web_guard.js").read_text()
    )
    monkeypatch.setenv("NEMO_GYM_EXA_BASE_URL", "http://cache.invalid/mcp")
    monkeypatch.setenv("NEMO_GYM_CONTAMINATION_GUARD", "0")
    monkeypatch.setenv("NEMO_GYM_BASH_GUARD", "0")
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_WEBSEARCH_TYPE", raising=False)
    result = subprocess.run(
        [runtime, str(Path(__file__).with_name("agentx_exa_cache_checks.mjs")), str(tmp_path)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cache plugin checks passed" in result.stdout
