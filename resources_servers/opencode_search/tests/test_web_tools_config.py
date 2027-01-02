# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from itertools import count
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig


@pytest.mark.parametrize(
    "grader", ["string_match_tool_rewards", "math_tool_rewards", "mcqa_tool_rewards", "llm_judge_tool_rewards"]
)
def test_cache_is_independent_of_grader_and_preserves_offline_agent(tmp_path, monkeypatch, grader):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("GYM_WEB_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("EXA_API_KEY", "test-exa-key")
    monkeypatch.setattr("nemo_gym.config.global_config.gethostbyname", lambda _: "192.0.2.20")
    ports = count(12000)
    monkeypatch.setattr("nemo_gym.config.global_config._find_open_port_using_range", lambda **_: next(ports))
    binding = {"type": "resources_servers", "name": "grader"}
    base_agent = {
        "entrypoint": "app.py",
        "host": "127.0.0.1",
        "model": "test-model",
        "model_server": {"type": "responses_api_models", "name": "policy_model"},
        "resources_server": binding,
        "network_access": "model_only",
        "plugins": [],
        "sandbox_config": {"image": "test-image", "env": {"KEEP_ENV": "kept"}, "files": {"/work/keep.txt": "kept"}},
        "opencode_config": {"permission": {"websearch": "deny", "webfetch": "deny"}},
    }
    web_agent = copy.deepcopy(base_agent)
    web_agent.update(network_access="inherit", plugins="${opencode_web_cache_plugins}")
    web_agent["opencode_config"]["permission"] = {"websearch": "allow", "webfetch": "allow"}
    web_agent["sandbox_config"]["env"].update(
        {
            "EXA_API_KEY": "${opencode_web_cache_env.EXA_API_KEY}",
            "OPENCODE_ENABLE_EXA": "${opencode_web_cache_env.OPENCODE_ENABLE_EXA}",
            "NEMO_GYM_EXA_BASE_URL": "${opencode_web_cache_env.NEMO_GYM_EXA_BASE_URL}",
        }
    )
    web_agent["sandbox_config"]["files"].update(
        {"/opt/nemo-gym/opencode-web-cache.mjs": "${opencode_web_cache_plugin}"}
    )
    resource = {"entrypoint": "app.py", "host": "127.0.0.1", "domain": "agent"}
    if grader in {"math_tool_rewards", "llm_judge_tool_rewards"}:
        resource["judge_model_server"] = {"type": "responses_api_models", "name": "policy_model"}
        resource["judge_responses_create_params"] = {"input": []}
    initial = {
        "config_paths": [
            str(root / "responses_api_models/vllm_model/configs/vllm_model_for_training.yaml"),
            str(root / "resources_servers/opencode_search/configs/web_tools_cache.yaml"),
        ],
        "opencode_web_cache_plugin": (
            root / "responses_api_agents/opencode_sandboxed_agent/plugins/nemo_gym_web_guard.js"
        )
        .read_text()
        .replace("${", r"\${"),
        "web_tools_cache_sandbox_image": "test-image",
        "policy_model_name": "test-model",
        "policy_base_url": "http://localhost:9999/v1",
        "policy_api_key": "test",
        "grader": {"resources_servers": {grader: resource}},
        "web_agent": {"responses_api_agents": {"opencode_agent": web_agent}},
        "offline_agent": {"responses_api_agents": {"opencode_agent": base_agent}},
    }
    for name in ("web_agent", "offline_agent"):
        initial[name + "_environment"] = {
            "environment_servers": {
                "single_agent_turn": {
                    "entrypoint": "app.py",
                    "agent_server": {"type": "responses_api_agents", "name": name},
                    "resources_server": binding,
                }
            }
        }
    merged = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(initial),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            skip_exporters=True,
        )
    )
    resolved = OmegaConf.to_container(merged, resolve=True)
    web = resolved["web_agent"]["responses_api_agents"]["opencode_agent"]
    offline = resolved["offline_agent"]["responses_api_agents"]["opencode_agent"]
    for name, agent in (("web_agent", web), ("offline_agent", offline)):
        assert agent["resources_server"] == binding
        assert (
            resolved[name + "_environment"]["environment_servers"]["single_agent_turn"]["resources_server"] == binding
        )
    assert web["sandbox_config"]["env"]["KEEP_ENV"] == "kept"
    assert web["sandbox_config"]["files"]["/work/keep.txt"] == "kept"
    assert all(path in web["sandbox_config"]["files"] for path in web["plugins"])
    assert (
        web["sandbox_config"]["files"]["/opt/nemo-gym/opencode-web-cache.mjs"]
        == (root / "responses_api_agents/opencode_sandboxed_agent/plugins/nemo_gym_web_guard.js").read_text()
    )
    assert all("web-filter" not in path for path in web["sandbox_config"]["files"])
    assert offline["network_access"] == "model_only"
    assert offline["plugins"] == []
    assert offline["sandbox_config"] == base_agent["sandbox_config"]
    assert offline["opencode_config"]["permission"] == {"websearch": "deny", "webfetch": "deny"}
    cache = resolved["web_cache"]["resources_servers"]["opencode_search"]
    assert cache["host"] == "192.0.2.20"
    assert web["sandbox_config"]["env"]["NEMO_GYM_EXA_BASE_URL"] == f"http://{cache['host']}:{cache['port']}/mcp"
    assert web["sandbox_config"]["env"]["EXA_API_KEY"] == "test-exa-key"
    assert "EXA_API_KEY" not in offline["sandbox_config"]["env"]
    assert resolved["grader"]["resources_servers"][grader]["host"] == "127.0.0.1"
