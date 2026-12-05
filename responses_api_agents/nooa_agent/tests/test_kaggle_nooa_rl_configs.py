# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from omegaconf import OmegaConf

from responses_api_agents.nooa_agent.config import NOOASandboxConfig
from responses_api_agents.nooa_agent.cpu_slots import cpu_slots, parse_cpu_list


# The window-RL agent configs shipped with the kaggle_nooa_rl resources server.
CONFIGS = Path(__file__).resolve().parents[3] / "resources_servers" / "kaggle_nooa_rl" / "configs"


def agent(file: str, name: str) -> dict:
    return OmegaConf.to_container(OmegaConf.load(CONFIGS / file)[name].responses_api_agents.nooa_agent)


def test_node_a_agent_is_the_node_b_agent_with_its_own_cpu_layout() -> None:
    node_b = agent("kaggle_nooa_rl.yaml", "kaggle_nooa_rl_agent")
    node_a = agent("kaggle_nooa_rl_agent_node_a.yaml", "kaggle_nooa_rl_agent_a")
    pin_b = node_b["nooa"]["sandbox"].pop("cpu_pinning")
    pin_a = node_a["nooa"]["sandbox"].pop("cpu_pinning")
    assert node_a == node_b
    assert {**pin_a, "reserved_cpus": None} == {**pin_b, "reserved_cpus": None}
    # On a 128-CPU example node, 2-CPU slots (= the thread caps): 54 and 42 slots.
    assert pin_b["cpus_per_episode"] == 2 and node_b["nooa"]["sandbox"]["extra_env"]["OMP_NUM_THREADS"] == "2"
    slots = [len(cpu_slots(set(range(128)), parse_cpu_list(p["reserved_cpus"]), 2)) for p in (pin_b, pin_a)]
    assert slots == [54, 42]
    # Window RL caps: shell 1200 s; GPU 3600 s of run time after up to 1800 s in the queue.
    sandbox = node_b["nooa"]["sandbox"]
    assert (sandbox["max_shell_secs"], sandbox["max_gpu_secs"], sandbox["max_gpu_queue_secs"]) == (1200, 3600, 1800)
    NOOASandboxConfig(**{**node_a["nooa"]["sandbox"], "python": "/x", "cpu_pinning": pin_a})


def test_episode_caps_iterations_400_and_replies_16k() -> None:
    for file, name in [
        ("kaggle_nooa_rl.yaml", "kaggle_nooa_rl_agent"),
        ("kaggle_nooa_rl_agent_node_a.yaml", "kaggle_nooa_rl_agent_a"),
    ]:
        config = agent(file, name)
        sandbox = config["nooa"]["sandbox"]
        assert (sandbox["max_iterations"], sandbox["max_tokens"]) == (400, 16384)
        assert config["max_policy_calls"] > sandbox["max_iterations"]  # room for model-call retries
