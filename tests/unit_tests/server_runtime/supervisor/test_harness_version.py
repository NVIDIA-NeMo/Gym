# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from omegaconf import OmegaConf

from nemo_gym.config import harness_version as runtime_versions
from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.config.harness_version import activate_wrapped_version, agent_bundle_pin, wrapped_version_field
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


@pytest.mark.parametrize(
    ("agent", "version", "expected"),
    [
        ("pool_agent", "v1.0.16", "v1.0.16"),
        ("copilot_agent", "1.2.3", "1.2.3"),
        ("goose_agent", "v1.54.0", "1.54.0"),
    ],
)
def test_published_versions_reach_the_native_installer(agent, version, expected, monkeypatch):
    lookups = []

    def lookup(url, key):
        lookups.append(url)
        return version

    monkeypatch.setattr(versions, "_lookup", lookup)
    field = {"pool_agent": "pool_version", "copilot_agent": "copilot_version", "goose_agent": "goose_version"}[agent]
    config = OmegaConf.create({field: "latest", "npm_registry": "https://mirror.example"})
    versions.resolve_harness_version(agent, config)
    assert config[field] == expected
    if agent == "copilot_agent":
        assert lookups == ["https://mirror.example/@github%2fcopilot/latest"]


def test_python_release_overrides_both_openhands_packages_in_a_private_environment(tmp_path):
    config = OmegaConf.create({"openhands_version": "1.59.1"})
    versions.resolve_harness_version("openhands_agent", config)
    base = OmegaConf.create({"uv_venv_dir": str(tmp_path), "head_server_deps": ["parent==1"]})
    setup = versions.python_harness_setup("openhands_agent", config, base)
    assert setup.uv_venv_dir != base.uv_venv_dir
    assert setup.head_server_deps == ["parent==1", "openhands-sdk==1.59.1", "openhands-tools==1.59.1"]
    assert setup.head_server_constraints == ["openhands-sdk==1.59.1", "openhands-tools==1.59.1"]
    assert base.head_server_deps == ["parent==1"]


def test_prefetch_builds_each_selected_environment_once(tmp_path, monkeypatch):
    from nemo_gym.cli import env

    def server(version):
        settings = {"entrypoint": "reflection_agent.py", "langgraph_version": version}
        return {"responses_api_agents": {"langgraph_agent": settings}}

    config = OmegaConf.create(
        {
            "uv_venv_dir": str(tmp_path),
            "head_server_deps": [],
            "skip_venv_if_present": False,
            "python_version": "3.13",
            "first": server("1.2.17"),
            "latest": server("latest"),
            "same": server("1.2.18"),
        }
    )
    monkeypatch.setattr(env, "get_global_config_dict", lambda **kwargs: config)
    monkeypatch.setattr(versions, "_lookup", lambda *_: "1.2.18")
    run = Mock(return_value=Mock(wait=Mock(return_value=0)))
    monkeypatch.setattr(env, "run_command", run)
    env.prefetch()
    calls = run.call_args_list
    assert [call.kwargs["server_name"] for call in calls] == ["first", "latest"]
    for call, version in zip(calls, ("1.2.17", "1.2.18"), strict=True):
        server_config = config[call.kwargs["server_name"]].responses_api_agents.langgraph_agent
        setup = versions.python_harness_setup("langgraph_agent", server_config, config)
        assert server_config.langgraph_version == version
        assert str(env.get_venv_path(call.args[1], setup)) in call.args[0]
        assert f"--requirement langgraph=={version}" in call.args[0]
        assert "--index-package langgraph" in call.args[0]


def test_nooa_fork_and_sandbox_archive_use_the_same_commit(tmp_path):
    sha = "a" * 40
    repo = "https://github.com/example/labs-OO-Agents"
    cfg = OmegaConf.create({"nooa_version": sha, "harness_repo": repo})
    versions.resolve_harness_version("nooa_agent", cfg)
    base = OmegaConf.create({"uv_venv_dir": str(tmp_path)})
    setup = versions.python_harness_setup("nooa_agent", cfg, base)
    assert not setup.harness_index_packages
    assert list(setup.head_server_deps) == [
        f"nooa @ git+{repo}.git@{sha}",
        f"nooa-cli @ git+{repo}.git@{sha}#subdirectory=packages/nooa-cli",
        f"nooa-bench @ git+{repo}.git@{sha}#subdirectory=packages/nooa-bench",
    ]
    assert versions.harness_environment("nooa_agent", cfg, hermes_source=None) == {
        "NEMO_GYM_NOOA_SOURCE": f"{repo}/archive/{sha}.tar.gz"
    }


@pytest.mark.parametrize(
    ("name", "field", "installer_env", "spec"),
    [
        ("claude_code", "claude_code_version", "CLAUDE_SPEC", "@anthropic-ai/claude-code@1.2.3"),
        ("cline", "cline_version", "CLINE_VERSION", "1.2.3"),
        ("terminus_2", "harbor_version", "HARBOR_SPEC", "harbor==1.2.3"),
        ("nemo_fabric", "nemo_fabric_version", "NEMO_FABRIC_SPEC", "nemo-fabric[mini-swe-agent,relay]==1.2.3"),
    ],
)
def test_portable_bundle_resolves_and_caches_each_added_harness_pin(monkeypatch, name, field, installer_env, spec):
    lookup = Mock(return_value="1.2.3")
    monkeypatch.setattr(versions, "_lookup", lookup)
    module = f"responses_api_agents.{name}_agent.app"
    config = OmegaConf.create({"agent_server_module": module, "agent_kwargs": {field: "latest"}})
    versions.resolve_harness_version("anyterminal_agent", config)
    assert config.agent_kwargs[field] == "1.2.3"
    assert wrapped_version_field(module, config.agent_kwargs) == field
    suffix, env = agent_bundle_pin(name, config.agent_kwargs)
    assert env == {installer_env: spec}
    assert suffix and suffix != agent_bundle_pin(name, {field: "1.2.2"})[0]
    lookup.assert_called_once()


def test_wrapped_cli_precedes_an_unrelated_binary_without_replacing_task_python(tmp_path, monkeypatch):
    task = tmp_path / "task"
    bundle = tmp_path / "bundle"
    dist = bundle / "lib/node_modules/@anthropic-ai/claude-code"
    dist.mkdir(parents=True)
    (dist / "package.json").write_text(json.dumps({"version": "2.0.1"}))
    for bindir in (task, bundle / "bin"):
        bindir.mkdir(parents=True)
        for exe in ("claude", "python"):
            (bindir / exe).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(task))
    module = "responses_api_agents.claude_code_agent.app"
    settings = {"claude_code_version": "2.0.1"}
    activate_wrapped_version(module, settings, settings.keys(), runtime_dir=str(bundle))
    assert Path(shutil.which("claude")).resolve() == bundle / "bin/claude"
    assert Path(shutil.which("python")) == task / "python"


def test_fabric_alias_checks_the_distribution_in_the_wrapper_interpreter(monkeypatch):
    lookup = Mock(return_value="0.7.0")
    monkeypatch.setattr(versions, "_lookup", lookup)
    dist = Mock(version="0.6.1")
    monkeypatch.setattr(runtime_versions.metadata, "distribution", Mock(return_value=dist))
    config = OmegaConf.create({"agent": "mini_swe", "agent_kwargs": {"nemo_fabric_version": "latest"}})
    versions.resolve_harness_version("harness_agent", config)
    assert config.agent_kwargs.nemo_fabric_version == "0.7.0"
    lookup.assert_called_once_with("https://pypi.org/pypi/nemo-fabric/json", "info.version")
    with pytest.raises(ValueError, match="Expected nemo-fabric 0.7.0"):
        activate_wrapped_version(
            "responses_api_agents.nemo_fabric_agent.app", config.agent_kwargs, config.agent_kwargs
        )
    dist.version = "0.7.0"
    activate_wrapped_version("responses_api_agents.nemo_fabric_agent.app", config.agent_kwargs, config.agent_kwargs)


def test_wrapped_hermes_source_reaches_the_supervisor_environment():
    source = "git+https://github.com/example/hermes.git@" + "a" * 40
    assert versions.harness_environment("harness_agent", OmegaConf.create({}), hermes_source=source) == {
        "HERMES_SPEC": source
    }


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
