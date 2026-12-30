# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ComputeEval Harbor overlay: GPU sandboxes get the same block, the pool's labels, and no open internet."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from environment_servers.harbor.app import HarborEnvironmentServerConfig
from nemo_gym.rollouts.rollout_recovery import _normalize_runtime_references


ROOT = Path(__file__).resolve().parents[3]
SHIPPED = ROOT / "nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml"
OVERLAY = ROOT / "environments/harbor/compute_eval/harbor_sandbox.yaml"
RESUMABLE = ROOT / "environments/harbor/compute_eval/harbor_sandbox_resumable.yaml"
DOCKER_GPU = ROOT / "environments/harbor/compute_eval/docker_gpu.yaml"
PREPARE = ROOT / "benchmarks/compute_eval/prepare.yaml"


@pytest.fixture(autouse=True)
def pool_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shipped block reads the pool's endpoint and key from the environment."""
    monkeypatch.setenv("OPENSANDBOX_DOMAIN", "https://pool.invalid")
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")


def merged(**extra: object) -> dict:
    config = OmegaConf.merge(OmegaConf.load(SHIPPED), OmegaConf.load(OVERLAY), OmegaConf.create(extra))
    return OmegaConf.to_container(config, resolve=True)


def test_gpu_sandboxes_use_the_same_block_as_the_default_sandbox():
    config = merged()
    assert config["sandbox_gpu"]["default_metadata"] == config["sandbox"]["default_metadata"]
    assert config["sandbox_gpu"]["opensandbox"] == config["sandbox"]["opensandbox"]
    server = config["harbor_environment_server"]["environment_servers"]["harbor"]
    assert server["gpu_sandbox_provider"] == "sandbox_gpu"


def test_the_overlay_sets_no_labels_of_its_own():
    """Labels belong to one pool, so the overlay leaves the shipped metadata as it is."""
    assert "default_metadata" not in OmegaConf.load(OVERLAY)["sandbox"]
    shipped = OmegaConf.to_container(OmegaConf.load(SHIPPED), resolve=False)["sandbox"]["default_metadata"]
    assert merged()["sandbox_gpu"]["default_metadata"] == shipped


def test_gpu_sandboxes_get_the_labels_a_deployment_sets_for_its_pool():
    config = merged(sandbox={"default_metadata": {"example.com/resources": "custom"}})
    assert config["sandbox_gpu"]["default_metadata"]["example.com/resources"] == "custom"


def test_a_sandbox_may_queue_for_a_gpu_longer_than_the_shipped_limits_allow():
    shipped = OmegaConf.to_container(OmegaConf.load(SHIPPED), resolve=False)["sandbox"]["opensandbox"]["create"]
    config = merged()
    create = config["sandbox"]["opensandbox"]["create"]
    ready_timeout_s = config["harbor_environment_server"]["environment_servers"]["harbor"]["sandbox_ready_timeout_s"]
    # The overlay's comment quotes the shipped limits; keep it honest.
    assert shipped["retries"] == 10
    assert HarborEnvironmentServerConfig.model_fields["sandbox_ready_timeout_s"].default == 900
    assert create["retries"] > shipped["retries"]
    assert ready_timeout_s > 900
    # One create request may take the whole readiness wait.
    assert create["timeout_s"] > ready_timeout_s


def test_only_the_gym_host_is_reachable_from_a_sandbox():
    server = merged(default_host="10.1.2.3")["harbor_environment_server"]["environment_servers"]["harbor"]
    assert server["sandbox_provider_options"]["network_policy"] == {
        "defaultAction": "deny",
        "egress": [{"action": "allow", "target": "10.1.2.3"}],
    }


def egress(config: dict) -> list:
    server = config["harbor_environment_server"]["environment_servers"]["harbor"]
    return server["sandbox_provider_options"]["network_policy"]["egress"]


def model_server_types() -> list[str]:
    """The key each shipped model server config sits under, below `policy_model.responses_api_models`."""
    types = set()
    for path in sorted((ROOT / "responses_api_models").glob("*/configs/*.yaml")):
        servers = OmegaConf.to_container(OmegaConf.load(path), resolve=False).get("policy_model", {})
        types.update(servers.get("responses_api_models", {}))
    return sorted(types)


@pytest.mark.parametrize("model_type", model_server_types())
def test_the_egress_rule_follows_the_model_server_host_without_a_default_host(model_type: str):
    """`use_absolute_ip` puts the node's address on the model server only and leaves `default_host` unset."""
    config = merged(policy_model={"responses_api_models": {model_type: {"host": "10.4.5.6"}}})
    assert egress(config) == [{"action": "allow", "target": "10.4.5.6"}]


def test_an_explicit_default_host_wins_over_the_model_server_host():
    config = merged(
        default_host="10.1.2.3", policy_model={"responses_api_models": {"vllm_model": {"host": "10.4.5.6"}}}
    )
    assert egress(config) == [{"action": "allow", "target": "10.1.2.3"}]


def test_the_egress_rule_falls_back_to_localhost_without_any_host():
    assert egress(merged()) == [{"action": "allow", "target": "127.0.0.1"}]


def test_the_docker_overlay_routes_gpu_tasks_to_a_gpu_block():
    config = OmegaConf.to_container(OmegaConf.load(DOCKER_GPU), resolve=False)
    server = config["harbor_environment_server"]["environment_servers"]["harbor"]
    assert server["gpu_sandbox_provider"] in config


def test_the_prepare_config_names_the_exporter_and_its_locked_environment():
    """`gym eval prepare` reads this entry; the paths must exist, or the task folders are never written."""
    agent = OmegaConf.load(PREPARE)["mini_swe_agent"]["responses_api_agents"]["mini_swe_agent"]
    (dataset,) = agent["datasets"]
    assert dataset["type"] == "benchmark"
    assert (ROOT / dataset["prepare_script"]).is_file()
    assert (ROOT / dataset["prepare_project"] / "uv.lock").is_file()
    # prepare.py returns this path (ROWS_PATH), and Gym refuses a prepare script that returns another one.
    assert dataset["jsonl_fpath"] == "benchmarks/compute_eval/data/tasks.jsonl"


def saved_egress(node_address: str, *overlays: Path) -> list:
    """The egress rule as the resume check saves it: runtime references normalized, then resolved."""
    model_server = {"policy_model": {"responses_api_models": {"vllm_model": {"host": node_address}}}}
    config = OmegaConf.merge(OmegaConf.load(SHIPPED), *(OmegaConf.load(path) for path in overlays), model_server)
    raw = _normalize_runtime_references(OmegaConf.to_container(config, resolve=False))
    return egress(OmegaConf.to_container(OmegaConf.create(raw), resolve=True))


def test_the_resumable_overlay_keeps_the_node_address_out_of_the_saved_run_identity():
    first, second = (saved_egress(address, OVERLAY, RESUMABLE) for address in ("10.0.0.1", "10.0.0.2"))
    assert first == second
    # Without it the rule saves the address, which is why a job on another node is refused.
    assert saved_egress("10.0.0.1", OVERLAY) != saved_egress("10.0.0.2", OVERLAY)


def test_the_resumable_overlay_still_allows_the_model_server_host():
    config = OmegaConf.merge(
        OmegaConf.load(SHIPPED),
        OmegaConf.load(OVERLAY),
        OmegaConf.load(RESUMABLE),
        {"policy_model": {"responses_api_models": {"vllm_model": {"host": "10.0.0.1"}}}},
    )
    assert egress(OmegaConf.to_container(config, resolve=True)) == [{"action": "allow", "target": "10.0.0.1"}]


def test_the_resumable_overlay_has_no_top_level_reference_to_a_host_gym_sets_later():
    # Gym reads every top-level value before it gives the servers their hosts.
    overlay = OmegaConf.to_container(OmegaConf.load(RESUMABLE), resolve=False)
    assert list(overlay) == ["harbor_environment_server"]
