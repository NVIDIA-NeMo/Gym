# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataset program boundary, cleanup and owner-policy regressions."""

import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nemo_gym.sandbox import SandboxConfig, SandboxSpec
from resources_servers.cuagym import app, episode_code
from resources_servers.cuagym.schemas import CuaGymResourcesServerConfig


@pytest.mark.parametrize("failure", [None, "start", "exec", "timeout", "sandbox", "exit"])
def test_program_inputs_and_cleanup(monkeypatch, failure):
    calls = []
    captured = {}

    class Boundary:
        def __init__(self, provider, spec):
            captured.update(provider=provider, spec=spec)

        def __enter__(self):
            return self

        def start(self):
            calls.append("start")
            if failure == "start":
                raise RuntimeError("provider start failed")

        def exec(self, command, **kwargs):
            calls.append("exec")
            captured.update(command=command, options=kwargs)
            if failure == "exec":
                raise RuntimeError("provider exec failed")
            return SimpleNamespace(
                return_code=7 if failure == "exit" else 0,
                stdout="REWARD: 0.5",
                stderr=None,
                error_type=failure if failure in {"timeout", "sandbox"} else None,
            )

        def __exit__(self, *args):
            calls.append("stop")

    monkeypatch.setenv("HOME", "/host/private")
    monkeypatch.setenv("NEMO_GYM_CONFIG_DICT", "host secret")
    monkeypatch.setattr(episode_code, "Sandbox", Boundary)
    spec = SandboxSpec(
        image="runtime@sha256:123",
        ttl_s=300,
        env={"UNRELATED_SECRET": "must not cross"},
        files={"/host/config": "must not cross"},
        provider_options={"network_policy": "hub-only"},
    )
    kwargs = dict(timeout_seconds=25, provider={"remote": {}}, spec=spec, extra_env={"CUA_GYM_AGENT_ANSWER": "answer"})
    if failure in {"start", "exec", "sandbox"}:
        with pytest.raises(RuntimeError):
            episode_code.run_code("print('REWARD: 0.5')", **kwargs)
    elif failure == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            episode_code.run_code("print('REWARD: 0.5')", **kwargs)
    else:
        result = episode_code.run_code("print('REWARD: 0.5')", **kwargs)
        assert result.returncode == (7 if failure == "exit" else 0)
        assert result.stdout == "REWARD: 0.5"
        assert result.stderr == ""
    assert calls[-1] == "stop"
    assert captured["spec"].env == {"CUA_GYM_AGENT_ANSWER": "answer"}
    assert captured["spec"].files == {"/tmp/cuagym-program.py": "print('REWARD: 0.5')"}
    assert captured["spec"].provider_options == spec.provider_options
    assert captured["spec"].ttl_s == 300
    assert spec.env == {"UNRELATED_SECRET": "must not cross"}
    if "exec" in calls:
        assert captured["command"] == ["python3", "/tmp/cuagym-program.py"]
        assert captured["options"] == {"cwd": "/tmp", "timeout_s": 25}


def test_program_has_no_host_fallback(monkeypatch):
    monkeypatch.setattr(episode_code, "Sandbox", MagicMock(side_effect=AssertionError("must not start")))
    with pytest.raises(RuntimeError, match="configured sandbox"):
        episode_code.run_code("raise AssertionError('host execution')", timeout_seconds=1)


def test_program_rejects_non_task_environment(monkeypatch):
    boundary = MagicMock()
    monkeypatch.setattr(episode_code, "Sandbox", boundary)
    with pytest.raises(ValueError, match="Unsupported episode"):
        episode_code.run_code(
            "", timeout_seconds=1, provider={"remote": {}}, spec=SandboxSpec(), extra_env={"HOME": "/host/private"}
        )
    boundary.assert_not_called()


def test_program_owner_allows_only_hub_hosts(monkeypatch):
    config = CuaGymResourcesServerConfig(
        name="cuagym",
        host="127.0.0.1",
        port=8080,
        entrypoint="app.py",
        hub_base_url="http://hub.example",
        sandbox_provider="programs",
        episode_sandbox_image="program-runtime",
        episode_sandbox=SandboxConfig(
            network="model_and_tools",
            model_server="policy",
            tool_servers=["private-tool"],
            allowed_hosts=["unrelated.example"],
            env={"TOKEN": "secret"},
        ),
    )
    server = app.CuaGymResourcesServer.model_construct(
        config=config, server_client=SimpleNamespace(global_config_dict={"programs": {"remote": {}}})
    )
    owner = MagicMock()
    owner.spec.return_value = SandboxSpec(image="program-runtime")
    monkeypatch.setattr(type(server), "sandboxes", property(lambda self: owner))
    monkeypatch.setattr(app, "endpoint_overrides", lambda: {"endpoints": {"judge": "http://judge.example:9000"}})
    result = server._episode_program_sandbox()
    effective = owner.spec.call_args.args[0]
    assert result["provider"] == {"remote": {}}
    assert effective.network == "hosts_only"
    assert effective.allowed_hosts == ["hub.example", "judge.example"]
    assert effective.env == {}
    assert effective.ttl_s == 300
    assert effective.model_server is None
    assert effective.tool_servers == []
    assert effective.provider_options == {}
    owner.spec.assert_called_once()
    owner.spec.side_effect = ValueError("provider cannot apply network hosts_only")
    with pytest.raises(ValueError, match="cannot apply"):
        server._episode_program_sandbox()


def test_program_owner_rejects_missing_provider_or_image():
    config = CuaGymResourcesServerConfig(name="cuagym", host="127.0.0.1", port=8080, entrypoint="app.py")
    server = app.CuaGymResourcesServer.model_construct(config=config)
    with pytest.raises(ValueError, match="Configure sandbox_provider"):
        server._episode_program_sandbox()
