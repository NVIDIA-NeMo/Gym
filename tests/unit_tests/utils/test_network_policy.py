# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from nemo_gym.utils import network_policy
from nemo_gym.utils.network_policy import model_server_hosts


def test_model_server_hosts_are_the_reachable_hosts_of_the_configs_model_servers(monkeypatch: pytest.MonkeyPatch):
    config = {
        "policy_model": {"responses_api_models": {"vllm_model": {"host": "10.0.0.7", "port": 8000}}},
        "judge_model": {"responses_api_models": {"openai_model": {"host": "judge.internal", "port": 8001}}},
        "same_host_model": {"responses_api_models": {"vllm_model": {"host": "10.0.0.7", "port": 8002}}},
        "local_model": {"responses_api_models": {"vllm_model": {"host": "127.0.0.1", "port": 8003}}},
        "unbound_model": {"responses_api_models": {"vllm_model": {"port": 8004}}},
        "agent": {"responses_api_agents": {"simple_agent": {"host": "10.0.0.9", "port": 9000}}},
        "policy_model_name": "some-model",
    }
    monkeypatch.setattr(network_policy, "maybe_get_global_config_dict", lambda: config)
    assert model_server_hosts() == ["10.0.0.7", "judge.internal"]


def test_model_server_hosts_is_empty_without_a_gym_config(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(network_policy, "maybe_get_global_config_dict", lambda: None)
    assert model_server_hosts() == []
