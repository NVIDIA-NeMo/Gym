# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Browser boundary protocol tests. A fake provider is not an isolation attestation."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nemo_gym.sandbox import SandboxSpec
from resources_servers.cuagym import browser_sandbox, browser_worker
from resources_servers.cuagym.schemas import CuaGymResourcesServerConfig


def config(**kwargs):
    return CuaGymResourcesServerConfig(name="cuagym", host="127.0.0.1", port=8080, entrypoint="app.py", **kwargs)


def test_browser_receives_only_explicit_settings_and_no_host_grants():
    original = SandboxSpec(
        image="browser-runtime",
        env={"MODEL_KEY": "private"},
        files={"/host/home": "private"},
        provider_options={"network_policy": "hub-only"},
        ports=(9999,),
        sidecars=(),
    )
    result = browser_sandbox.browser_spec(original, config(), {"endpoints": {"app": "http://hub"}, "sessions": {}})
    assert result.image == original.image
    assert result.provider_options == original.provider_options
    assert result.user == "65532"
    assert result.ports == ()
    assert result.env == {"CUA_GYM_ENDPOINTS_YAML": browser_sandbox.ENDPOINTS_PATH, "HOME": "/tmp/cuagym-home"}
    assert set(result.files) == {browser_sandbox.CONFIG_PATH, browser_sandbox.ENDPOINTS_PATH}
    settings = json.loads(result.files[browser_sandbox.CONFIG_PATH])
    assert settings["viewport_width"] == 1920
    assert not ({"sandbox_provider", "episode_sandbox", "browser_sandbox", "global_config_dict"} & settings.keys())
    assert original.env == {"MODEL_KEY": "private"}


@pytest.mark.parametrize(
    "provider",
    [
        {"local": {}},
        {"opensandbox": {"create": {"volumes": [{"hostPath": "/home"}]}}},
        {"opensandbox": {"shared_storage": {"host_path": "/shared"}}},
        {"opensandbox": {"setup": {"commands": ["copy-host-credentials"]}}},
        {"opensandbox": {"setup": {"env": {"TOKEN": "private"}}}},
        {"opensandbox": {"networking": {"loopback_forwarding": True}}},
    ],
)
def test_provider_cannot_inherit_host_access(provider):
    with pytest.raises(ValueError):
        browser_sandbox.isolated_browser_provider(provider)


def test_isolated_provider_keeps_control_plane_credentials_outside_spec():
    provider = {
        "opensandbox": {"connection": {"api_key": "provider-only"}, "networking": {"enforces_network_policy": True}}
    }
    assert browser_sandbox.isolated_browser_provider(provider) == provider


def test_controller_uses_only_provider_transport_and_stops(monkeypatch):
    calls = []
    uploaded = []

    class Provider:
        def __init__(self, provider, spec):
            calls.append("construct")

        def start(self):
            calls.append("start")

        def upload(self, local, remote):
            uploaded.append(json.loads(local.read_text()))

        def exec(self, command, **kwargs):
            calls.append("exec")
            return SimpleNamespace(error_type=None, return_code=0)

        def download(self, remote, local):
            local.write_text(
                json.dumps({"result": {"healthy": True, "screenshot_b64": base64.b64encode(b"png").decode()}})
            )

        def stop(self):
            calls.append("stop")

    monkeypatch.setattr(browser_sandbox, "Sandbox", Provider)
    browser = browser_sandbox.RemoteBrowser(provider={"opensandbox": {}}, spec=SandboxSpec())
    browser.start()
    result = browser.call("step", tool_call={"name": "computer", "arguments": {}})
    browser.stop()
    assert result["screenshot"] == b"png"
    assert uploaded[-1] == {"operation": "step", "tool_call": {"name": "computer", "arguments": {}}}
    assert calls == ["construct", "start", "exec", "exec", "stop"]


def test_worker_never_launches_host_browser_on_provider_failure(monkeypatch):
    boundary = MagicMock()
    boundary.start.side_effect = RuntimeError("provider refused")
    monkeypatch.setattr(browser_sandbox, "RemoteBrowser", MagicMock(return_value=boundary))
    host_start = MagicMock()
    monkeypatch.setattr(browser_worker, "_start_xvfb", host_start)
    with pytest.raises(RuntimeError, match="provider refused"):
        browser_worker.CuaGymBrowserSession(
            config().model_dump(), browser_sandbox={"provider": {}, "spec": SandboxSpec()}
        )
    boundary.stop.assert_called_once()
    host_start.assert_not_called()


def test_controller_step_and_truncation_urls_stay_remote():
    worker = object.__new__(browser_worker.CuaGymBrowserSession)
    worker._remote_browser = MagicMock()
    worker._remote_browser.call.return_value = {"done": True, "final_urls": ["http://hub/final"]}
    result = worker.step({"name": "terminate"})
    assert result == {"done": True}
    assert worker._final_urls == ["http://hub/final"]
    worker._remote_browser.call.assert_called_once_with("step", tool_call={"name": "terminate"})


def test_browser_owner_enforces_network_policy_and_ttl(monkeypatch):
    from resources_servers.cuagym import app

    server = app.CuaGymResourcesServer.model_construct(
        config=config(hub_base_url="http://hub.example", sandbox_provider="sandbox", browser_sandbox_image="browser"),
        server_client=SimpleNamespace(global_config_dict={"sandbox": {"opensandbox": {}}}),
    )
    owner = MagicMock()
    owner.spec.return_value = SandboxSpec(image="browser", provider_options={"network_policy": "restricted"})
    monkeypatch.setattr(type(server), "sandboxes", property(lambda self: owner))
    monkeypatch.setattr(
        app, "endpoint_overrides", lambda: {"endpoints": {"app": "http://app.example"}, "sessions": {}}
    )
    result = server._browser_sandbox()
    effective = owner.spec.call_args.args[0]
    assert effective.network == "hosts_only"
    assert effective.ttl_s == 3600
    assert "hub.example" in effective.allowed_hosts
    assert "localhost" not in effective.allowed_hosts
    assert effective.env == {}
    assert result["spec"].provider_options == {"network_policy": "restricted"}
    owner.spec.side_effect = ValueError("packet policy unavailable")
    with pytest.raises(ValueError, match="packet policy unavailable"):
        server._browser_sandbox()


def test_runtime_close_keeps_hub_programs_and_reset_on_controller():
    from resources_servers.cuagym.browser_runtime import dispatch

    worker = MagicMock()
    worker.task = "must not reach hub reset"
    worker.close_episode.return_value = True
    assert dispatch(worker, {"operation": "close"}) == {"success": True}
    assert worker.task is None
    worker.close_episode.assert_called_once_with()
    with pytest.raises(ValueError, match="Unsupported"):
        dispatch(worker, {"operation": "evaluate"})
