# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import requests
from omegaconf import OmegaConf

from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.config.harness_version import agent_bundle_pin
from nemo_gym.server_runtime.supervisor import harness_build
from nemo_gym.server_runtime.supervisor import harness_version as versions
from nemo_gym.utils import release_metadata


@pytest.mark.parametrize(
    ("agent", "field", "key", "release"),
    [
        ("opencode_agent", "opencode_version", "tag_name", "v2.3.2"),
        ("openclaw_agent", "openclaw_version", "version", "2026.11.5"),
        ("pi_agent", "pi_version", "version", "1.5.2"),
    ],
)
def test_latest_is_pinned_before_worker_configs_are_serialized(monkeypatch, agent, field, key, release):
    lookups = []

    def lookup(url, lookup_key):
        lookups.append((url, lookup_key))
        return release

    monkeypatch.setattr(versions, "_lookup", lookup)
    config = OmegaConf.create({field: "latest"})
    assert versions.resolve_harness_version(agent, config) is None
    assert OmegaConf.create(OmegaConf.to_yaml(config))[field] == release.removeprefix("v")
    versions.resolve_harness_version(agent, config)
    assert len(lookups) == 1
    assert lookups[0][1] == key


def test_hermes_fork_pin_selects_worker_source_without_a_registry_lookup(monkeypatch):
    monkeypatch.setattr(versions, "_lookup", lambda *_: pytest.fail("exact pins do not need a release lookup"))
    sha = "a" * 40
    config = OmegaConf.create({"hermes_version": sha, "hermes_repo": "https://github.com/example/hermes"})
    assert (
        versions.resolve_harness_version("hermes_agent", config) == f"git+https://github.com/example/hermes.git@{sha}"
    )


@pytest.mark.parametrize("tag", ["v0.23.3", "0.23.3"])
def test_hermes_latest_follows_the_selected_repository(monkeypatch, tag):
    sha = "b" * 40
    urls = []

    def lookup(url, key):
        urls.append(url)
        return tag if key == "tag_name" else sha

    monkeypatch.setattr(versions, "_lookup", lookup)
    config = OmegaConf.create({"hermes_version": "latest", "hermes_repo": "https://github.com/example/hermes.git"})
    assert versions.resolve_harness_version("hermes_agent", config).endswith("@" + sha)
    assert urls == [
        "https://api.github.com/repos/example/hermes/releases/latest",
        f"https://api.github.com/repos/example/hermes/commits/{tag}",
    ]
    assert config.hermes_version == sha


@pytest.mark.parametrize("status", [403, 404])
def test_numeric_hermes_pin_only_retries_a_missing_prefixed_tag(monkeypatch, status):
    missing = Mock()
    missing.raise_for_status.side_effect = requests.HTTPError(response=Mock(status_code=status))
    release = Mock()
    release.json.return_value = {"sha": "a" * 40}
    get = Mock(side_effect=[missing, release])
    monkeypatch.setattr(versions.requests, "get", get)
    config = OmegaConf.create({"hermes_repo": "https://github.com/example/fork", "hermes_version": "0.23.3"})
    if status == 403:
        with pytest.raises(ValueError, match="Could not resolve"):
            versions.resolve_harness_version("hermes_agent", config)
        assert get.call_count == 1
    else:
        assert versions.resolve_harness_version("hermes_agent", config).endswith("@" + "a" * 40)
        assert [call.args[0].rsplit("/", 1)[1] for call in get.call_args_list] == ["v0.23.3", "0.23.3"]


@pytest.mark.parametrize(
    ("status", "headers", "delay"),
    [
        (403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1045"}, 45),
        (429, {"Retry-After": "17"}, 17),
    ],
)
def test_github_quota_backoff_and_recovery(monkeypatch, requests_mock, status, headers, delay):
    monkeypatch.setenv("GITHUB_TOKEN", "release-test")
    clock = Mock()
    clock.time.return_value = 1000
    clock.monotonic.return_value = 50
    monkeypatch.setattr(release_metadata, "time", clock)
    monkeypatch.setattr(release_metadata, "_github_retry_at", 0)
    monkeypatch.setattr(release_metadata, "_github_retry_token", None)
    github_url = "https://api.github.com/repos/anomalyco/opencode/releases/latest"
    github = requests_mock.get(
        github_url,
        [{"status_code": status, "headers": headers}, {"json": {"tag_name": "v2.3.2"}}],
    )
    config = OmegaConf.create({"opencode_version": "latest"})
    for _ in range(2):
        with pytest.raises(ValueError, match=rf"retry in {delay}s.*GITHUB_TOKEN.*exact release"):
            versions.resolve_harness_version("opencode_agent", config)
    assert github.call_count == 1
    assert github.last_request.headers["Authorization"] == "Bearer release-test"
    assert config.opencode_version == "latest"

    npm = requests_mock.get("https://registry.npmjs.org/openclaw/latest", json={"version": "2026.11.1"})
    npm_config = OmegaConf.create({"openclaw_version": "latest"})
    versions.resolve_harness_version("openclaw_agent", npm_config)
    assert npm_config.openclaw_version == "2026.11.1"
    assert "Authorization" not in npm.last_request.headers

    clock.monotonic.return_value += delay
    versions.resolve_harness_version("opencode_agent", config)
    assert config.opencode_version == "2.3.2"
    assert github.call_count == 2


@pytest.mark.parametrize("wrapper", ["anyswe_agent", "anyterminal_agent", "harness_agent", "harness_exa_search"])
@pytest.mark.parametrize("name", ["hermes", "opencode"])
def test_wrapped_latest_reaches_runtime_settings(monkeypatch, wrapper, name):
    release = "0.23.3" if name == "hermes" else "2.3.2"
    sha = "a" * 40
    lookup = Mock(side_effect=lambda _, key: sha if key == "sha" else "v" + release)
    monkeypatch.setattr(versions, "_lookup", lookup)
    selector = (
        {"agent_server_module": f"responses_api_agents.{name}_agent.app"}
        if wrapper in {"anyswe_agent", "anyterminal_agent"}
        else {"agent": name}
    )
    config = OmegaConf.create({**selector, "agent_kwargs": {f"{name}_version": "latest"}})
    source = versions.resolve_harness_version(wrapper, config)
    assert config.agent_kwargs[f"{name}_version"] == (sha if name == "hermes" else release)
    assert source == (f"git+https://github.com/NousResearch/hermes-agent.git@{sha}" if name == "hermes" else None)
    suffix, install_env = agent_bundle_pin(f"{name}_agent", config.agent_kwargs)
    assert suffix
    assert install_env == ({"HERMES_SPEC": source} if name == "hermes" else {"OPENCODE_VERSION": release})
    if name == "hermes":
        config.agent_kwargs.hermes_repo = "https://github.com/team/fork"
        fork_suffix, fork_env = agent_bundle_pin("hermes_agent", config.agent_kwargs)
        assert fork_suffix != suffix
        assert fork_env == {"HERMES_SPEC": f"git+https://github.com/team/fork.git@{sha}"}


def test_no_override_keeps_existing_defaults(monkeypatch):
    monkeypatch.setattr(versions, "_lookup", lambda *_: pytest.fail("unexpected network lookup"))
    config = OmegaConf.create({"pi_version": "0.80.2"})
    assert versions.resolve_harness_version("pi_agent", config) is None
    assert dict(config) == {"pi_version": "0.80.2"}
    assert versions.resolve_harness_version("hermes_agent", OmegaConf.create({})) is None


@pytest.mark.parametrize(
    ("preset", "pin"),
    [
        ("benchmarks/deepsearchqa/configs/deepsearchqa_openclaw.yaml", "2026.6.11"),
        ("benchmarks/deepsearchqa/configs/deepsearchqa_pi.yaml", "0.80.2"),
        ("benchmarks/gdpval/openclaw.yaml", "2026.11.5"),
        ("benchmarks/gdpval/pi.yaml", "1.5.2"),
        ("benchmarks/job_bench/pi.yaml", "1.5.2"),
        ("benchmarks/swe_atlas_qa/openclaw.yaml", "2026.11.5"),
        ("benchmarks/widesearch/configs/widesearch_openclaw.yaml", "2026.6.11"),
        ("benchmarks/widesearch/configs/widesearch_pi.yaml", "0.80.2"),
        ("benchmarks/workspace_bench/pi.yaml", "1.5.2"),
        ("environments/openclaw_math/config.yaml", "2026.11.5"),
        ("environments/openclaw_reasoning_gym/config.yaml", "2026.11.5"),
        ("environments/pi_math/config.yaml", "1.5.2"),
        ("environments/pi_reasoning_gym/config.yaml", "1.5.2"),
        ("responses_api_agents/anyswe_agent/configs/anyswe_openclaw.yaml", "2026.11.5"),
        ("responses_api_agents/anyswe_agent/configs/anyswe_pi.yaml", "1.5.2"),
        ("responses_api_agents/anyterminal_agent/configs/anyterminal_openclaw.yaml", "2026.6.11"),
        ("responses_api_agents/openclaw_agent/configs/openclaw_agent.yaml", "2026.11.5"),
        ("responses_api_agents/pi_agent/configs/pi_agent.yaml", "1.5.2"),
        ("responses_api_agents/pi_agent/configs/profiles/offline_science.yaml", "1.5.2"),
        ("responses_api_agents/pi_sandboxed_agent/configs/benchmark.yaml", "1.5.2"),
    ],
)
def test_preset_pin_reaches_the_installer(preset, pin, monkeypatch):
    root = Path(__file__).resolve().parents[4]
    config = OmegaConf.load(root / preset)
    (instance,) = GlobalConfigDictParser()._agent_instances(config)
    server = instance.server_config
    pins = server.get("agent_kwargs", server)
    key = "openclaw_version" if "openclaw" in preset else "pi_version"
    package = "openclaw" if key == "openclaw_version" else "@earendil-works%2fpi-coding-agent"
    assert pins[key] == pin

    lookup = Mock(return_value="2026.12.1")
    monkeypatch.setattr(versions, "_lookup", lookup)
    versions.resolve_harness_version(instance.agent_type, server)
    assert pins[key] == pin
    lookup.assert_not_called()
    pins[key] = "latest"
    versions.resolve_harness_version(instance.agent_type, server)
    versions.resolve_harness_version(instance.agent_type, server)
    assert pins[key] == "2026.12.1"
    lookup.assert_called_once_with(f"https://registry.npmjs.org/{package}/latest", "version")


@pytest.mark.parametrize(
    ("preset", "pin_path", "key", "override_pin"),
    [
        (
            "responses_api_agents/openclaw_agent/configs/openclaw_agent.yaml",
            "openclaw_agent.responses_api_agents.openclaw_agent",
            "openclaw_version",
            "2026.6.11",
        ),
        (
            "responses_api_agents/anyterminal_agent/configs/anyterminal_openclaw.yaml",
            "anyterminal_openclaw.responses_api_agents.anyterminal_agent.agent_kwargs",
            "openclaw_version",
            "2026.11.5",
        ),
        (
            "responses_api_agents/pi_agent/configs/pi_agent.yaml",
            "pi_agent.responses_api_agents.pi_agent",
            "pi_version",
            "0.80.2",
        ),
        (
            "benchmarks/widesearch/configs/widesearch_pi.yaml",
            "widesearch_pi_benchmark.responses_api_agents.harness_exa_search.agent_kwargs",
            "pi_version",
            "0.85.1",
        ),
    ],
)
def test_native_override_on_a_shipped_preset(preset, pin_path, key, override_pin):
    overrides = OmegaConf.create({"config_paths": [preset]})
    OmegaConf.update(overrides, f"{pin_path}.{key}", override_pin)
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT, overrides
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    pins = OmegaConf.select(config, pin_path)
    assert pins[key] == override_pin
    assert "harness_version" not in pins


@pytest.mark.parametrize("agent", ["opencode", "hermes"])
def test_cli_version_override_on_inherited_agent(agent, monkeypatch):
    instance = f"swebench_pro_{agent}_agent"
    key = f"{agent}_version"
    path = f"{instance}.responses_api_agents.{agent}_agent.{key}"
    preset_path = f"responses_api_agents/{agent}_agent/configs/{agent}_agent.yaml"
    preset = OmegaConf.load(Path(__file__).resolve().parents[4] / preset_path)
    assert key in preset[f"{agent}_agent"].responses_api_agents[f"{agent}_agent"]
    monkeypatch.setattr("sys.argv", ["gym", f"++{path}=latest"])
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                {"config_paths": [f"benchmarks/swebench/pro/{agent}.yaml"]},
            ),
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    assert OmegaConf.select(config, path) == "latest"


@pytest.mark.parametrize(
    ("name", "repo", "release"),
    [
        ("opencode", "https://github.com/anomalyco/opencode", "1.19.6"),
        ("openclaw", "https://github.com/openclaw/openclaw", "2026.11.5"),
    ],
)
def test_commit_on_shipped_config_selects_verified_build(tmp_path, monkeypatch, name, repo, release):
    root = Path(__file__).resolve().parents[4]
    agent = f"{name}_agent"
    preset = OmegaConf.load(root / f"responses_api_agents/{agent}/configs/{agent}.yaml")
    preset.cache_dir = str(tmp_path)
    settings = preset[agent].responses_api_agents[agent]
    field = f"{name}_version"
    assert settings[field] == release
    versions.resolve_harness_version(agent, settings)
    assert "harness_build" not in settings

    builds = []

    def build(name, repo, commit, destination, **kwargs):
        builds.append((repo, commit))
        data = f"{repo}@{commit}".encode()
        destination.write_bytes(data)
        return release, hashlib.sha256(data).hexdigest()

    monkeypatch.setattr(harness_build, "_build_in_sandbox", build)
    first, second = "a" * 40, "b" * 40
    fork = "https://github.com/example/fork"
    paths = []
    for source, revision in [(repo, first), (fork, first), (fork, second), (fork, first)]:
        agents = OmegaConf.create({"first": settings, "second": {field: "${first." + field + "}"}})
        config = agents.first
        config[field] = revision.upper()
        if source == fork:
            config[f"{name}_repo"] = fork + ".git"
        versions.resolve_harness_version(agent, config, global_config=preset)
        # Restart after a port collision. Other agent instances can still interpolate the same selector.
        versions.resolve_harness_version(agent, config, global_config=preset)
        if source == repo:
            versions.resolve_harness_version(agent, agents.second, global_config=preset)
            assert agents.second.harness_build == config.harness_build
        worker = OmegaConf.create(OmegaConf.to_yaml(config))
        assert worker[field] == revision
        assert worker.harness_build.version == release
        assert worker[f"{name}_repo"] == worker.harness_build.repo == source
        assert worker.harness_build.commit == revision
        expected = f"{source}@{revision}".encode()
        assert worker.harness_build.sha256 == hashlib.sha256(expected).hexdigest()
        paths.append(Path(worker.harness_build.path))
        assert paths[-1].read_bytes() == expected
    assert builds == [(repo, first), (fork, first), (fork, second)]
    assert paths[1] == paths[3]
    paths[1].write_bytes(paths[2].read_bytes())
    config = OmegaConf.create({field: first, f"{name}_repo": fork})
    with pytest.raises(ValueError, match="digest"):
        versions.resolve_harness_version(agent, config, global_config=preset)


@pytest.mark.parametrize(
    ("repo", "revision"),
    [
        ("https://github.com/example/fork", "latest"),
        ("https://github.com/example/fork", "1.19.6"),
        ("https://github.com/example/fork", None),
        ("https://github.com/example/fork", "deadbeef"),
        ("https://token@github.com/example/fork", "a" * 40),
        ("https://github.com/../fork", "a" * 40),
        ("file:///local/repo", "a" * 40),
        (None, "deadbeef"),
    ],
)
def test_invalid_source_never_falls_back_to_a_release(repo, revision):
    config = OmegaConf.create({"opencode_version": revision, "opencode_repo": repo})
    with pytest.raises(ValueError, match="opencode_repo|40-character Git commit SHA"):
        versions.resolve_harness_version("opencode_agent", config)


def test_failed_commit_build_leaves_no_selection_or_cache_and_retries(tmp_path, monkeypatch):
    sha = "a" * 40
    settings = OmegaConf.create({"openclaw_version": sha})
    config = OmegaConf.create({"cache_dir": str(tmp_path), "sandbox": {"docker": {}}})
    builder = MagicMock()
    sandbox = builder.return_value.__enter__.return_value
    sandbox.exec.return_value = Mock(error_type=None, return_code=128, stderr="remote: not our ref")
    monkeypatch.setattr(harness_build, "Sandbox", builder)
    with pytest.raises(ValueError, match=f"{sha}.*not our ref"):
        versions.resolve_harness_version("openclaw_agent", settings, global_config=config)
    assert dict(settings) == {"openclaw_version": sha}
    builder.return_value.__exit__.assert_called_once()

    def download(remote, path):
        if remote.endswith("/artifact"):
            path.write_bytes(b"different package")
        else:
            path.write_text("2026.11.5 " + "0" * 64)

    sandbox.exec.return_value = Mock(error_type=None, return_code=0)
    sandbox.download.side_effect = download
    with pytest.raises(ValueError, match="digest mismatch"):
        versions.resolve_harness_version("openclaw_agent", settings, global_config=config)
    assert dict(settings) == {"openclaw_version": sha}
    assert not list(tmp_path.rglob("openclaw.tgz"))
