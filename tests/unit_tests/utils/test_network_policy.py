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
import pytest

from nemo_gym.utils import network_policy
from nemo_gym.utils.network_policy import (
    check_default_network,
    default_network_hosts,
    model_server_hosts,
    public_network_options,
)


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


def test_default_network_hosts_add_the_model_servers_for_model_only_alone(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(network_policy, "model_server_hosts", lambda: ["10.0.0.7"])
    assert default_network_hosts("model_only", ["pypi.org"]) == ["10.0.0.7", "pypi.org"]
    assert default_network_hosts("hosts_only", ["pypi.org"]) == ["pypi.org"]
    assert default_network_hosts("no_network", []) == []


def test_check_default_network_returns_the_hosts_and_refuses_an_unknown_rule():
    assert check_default_network("create", "model_only", ["pypi.org"]) == ("pypi.org",)
    with pytest.raises(ValueError, match="create.network_rule must be one of"):
        check_default_network("create", "model_and_tools", [])


ALLOW_ALL = {"defaultAction": "allow", "egress": []}


@pytest.mark.parametrize(
    "provider_config", [{"opensandbox": {}}, {"e2b": None}, {"e2b": {"create": {"template": "t"}}}]
)
def test_a_public_task_gets_an_allow_policy_where_the_provider_denies_by_default(provider_config):
    options = public_network_options(provider_config, {"template": "base"})
    assert options == {"template": "base", "network_policy": ALLOW_ALL}


@pytest.mark.parametrize(
    ("provider_config", "options"),
    [
        ({"docker": {}}, {}),
        ({"opensandbox": {"create": {"network_rule": "inherit"}}}, {}),
        ({"opensandbox": {"create": {"network_rule": "no_network"}}}, {}),
        ({"e2b": {"create": {"network_rule": "hosts_only", "allowed_hosts": ["pypi.org"]}}}, {}),
        ({"e2b": {"create": {"allow_internet_access": False}}}, {}),
        ({"e2b": {"create": {"allow_internet_access": True}}}, {}),
        ({"e2b": {"create": {"network": {"deny_out": ["10.0.0.0/8"]}}}}, {}),
        ({"opensandbox": {}}, {"network_policy": {"defaultAction": "deny", "egress": []}}),
    ],
    ids=[
        "no-deny-default",
        "rule-inherit",
        "rule-no_network",
        "rule-hosts_only",
        "e2b-access-false",
        "e2b-access-true",
        "own-e2b-network",
        "own-policy",
    ],
)
def test_a_public_task_does_not_override_the_egress_a_provider_block_chooses(provider_config, options):
    assert public_network_options(provider_config, options) == options


def test_a_policy_that_is_none_counts_as_unset_and_an_empty_one_as_a_policy():
    # Both providers read a None policy as none given, so the task still needs its allow policy.
    assert public_network_options({"opensandbox": {}}, {"network_policy": None}) == {"network_policy": ALLOW_ALL}
    assert public_network_options({"opensandbox": {}}, {}) == {"network_policy": ALLOW_ALL}
    assert public_network_options({"opensandbox": {}}, {"network_policy": {}}) == {"network_policy": {}}
