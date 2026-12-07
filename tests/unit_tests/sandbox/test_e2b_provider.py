# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the e2b sandbox provider (SDK faked; no network)."""

import asyncio
import inspect
import json
import logging
import re
import shutil
import subprocess
import sys
import tomllib
import types
from importlib.metadata import version
from pathlib import Path
from unittest.mock import AsyncMock

import anyio
import pytest
from packaging.requirements import Requirement

from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME
from nemo_gym.package_info import __version__ as nemo_gym_version
from nemo_gym.sandbox import attribution
from nemo_gym.sandbox.api import AsyncSandbox, Sandbox
from nemo_gym.sandbox.providers import e2b as e2b_pkg
from nemo_gym.sandbox.providers.base import (
    ConnectableProvider,
    SandboxCapabilities,
    SandboxHandle,
    SandboxSnapshotError,
    SandboxSnapshotInfo,
    SandboxSnapshotNotFoundError,
    SandboxSpec,
    SandboxStatus,
    SupportsSandboxPauseResume,
    SupportsSandboxSnapshot,
    provider_capabilities,
)
from nemo_gym.sandbox.providers.e2b import _sdk as e2b_sdk
from nemo_gym.sandbox.providers.e2b import provider as e2b_provider
from nemo_gym.sandbox.providers.e2b.provider import (
    _API_PARAM_KEYS,
    _LOGIN_ENV_HOOK,
    _LOGIN_ENV_HOOK_PATH,
    E2BCreateError,
    E2BProvider,
    E2BSandboxUnreachableError,
    E2BSnapshotError,
)
from nemo_gym.sandbox.providers.registry import get_provider_class
from nemo_gym.utils import network_policy


pytestmark = pytest.mark.sandbox

_REAL_PROVIDER_REQUIRE_E2B_SDK = e2b_provider._require_e2b_sdk


# --------------------------------------------------------------------------
# Fake e2b SDK
# --------------------------------------------------------------------------


class FakeSandboxNotFound(Exception):
    pass


class FakeTimeout(Exception):
    pass


class FakeRateLimit(Exception):
    pass


class FakeCommandExit(Exception):
    def __init__(self, exit_code: int, stdout: str = "", stderr: str = "") -> None:
        super().__init__(f"exit {exit_code}")
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr


class FakeCommandResult:
    def __init__(self, stdout: str = "", stderr: str = "", exit_code: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code


class FakeConnectionConfig:
    integrations: list[str] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    @classmethod
    def set_integration(cls, integration: str) -> None:
        cls.integrations.append(integration)


class FakeHttpResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self.text = str(payload)
        self._payload = payload

    def json(self) -> object:
        return self._payload


class FakeApiClient:
    """The SDK's REST API client: records each POST and GET and answers with ``response`` and ``get_response``."""

    calls: list[dict] = []
    response = FakeHttpResponse(201, {"sandboxID": "sbx-rest"})
    get_calls: list[str] = []
    get_response: FakeHttpResponse | BaseException = FakeHttpResponse(200, {"state": "running"})

    def __init__(self, config: FakeConnectionConfig) -> None:
        self.config = config

    def get_async_httpx_client(self) -> "FakeApiClient":
        return self

    async def post(self, url: str, json: dict) -> FakeHttpResponse:
        FakeApiClient.calls.append({"url": url, "json": json, "config": self.config.kwargs})
        return FakeApiClient.response

    async def get(self, url: str) -> FakeHttpResponse:
        FakeApiClient.get_calls.append(url)
        if isinstance(FakeApiClient.get_response, BaseException):
            raise FakeApiClient.get_response
        return FakeApiClient.get_response


def _unparsed_404() -> json.JSONDecodeError:
    """What the SDK raises for AgentENV's empty-body 404: it parses the body before it checks the status."""
    try:
        json.loads("")
    except json.JSONDecodeError as error:
        return error
    raise AssertionError("an empty body must not parse")


# The real SDK's sandbox-scoped methods take `request_timeout` only -- they are
# bound to an already-connected sandbox. Mirroring that here (rather than a
# permissive **kwargs) is what catches connection params leaking onto them:
# the SDK raises `TypeError: unexpected keyword argument 'api_key'`.
_SANDBOX_SCOPED_ALLOWED = {"request_timeout"}


def _reject_connection_params(method: str, kwargs: dict) -> None:
    leaked = sorted((set(kwargs) & set(_API_PARAM_KEYS)) - _SANDBOX_SCOPED_ALLOWED)
    if leaked:
        raise TypeError(f"{method}() got an unexpected keyword argument {leaked[0]!r}")


class FakeCommandHandle:
    """Background handle: `wait()` replays a scripted sequence of outcomes.

    Falls back to the sandbox's `exec_behaviour` so a test can script an
    outcome once and have it apply in either exec mode.
    """

    def __init__(self, pid: int, outcomes: list, fallback=None) -> None:
        self.pid = pid
        self._outcomes = outcomes
        self._fallback = fallback
        self.waits = 0
        self.stdout = ""
        self.stderr = ""

    async def wait(self):
        self.waits += 1
        if self._outcomes:
            outcome = self._outcomes.pop(0)
        else:
            outcome = self._fallback or FakeCommandResult(stdout="ok")
        if isinstance(outcome, Exception):
            self.stdout = getattr(outcome, "stdout", "")
            self.stderr = getattr(outcome, "stderr", "")
            raise outcome
        return outcome


class FakeCommands:
    def __init__(self, sandbox: "FakeSandbox") -> None:
        self._sandbox = sandbox

    async def run(self, **kwargs):
        _reject_connection_params("Commands.run", kwargs)
        self._sandbox.exec_calls.append(kwargs)
        behaviour = self._sandbox.exec_behaviour
        if kwargs.get("background"):
            return FakeCommandHandle(self._sandbox.pid, self._sandbox.wait_outcomes, behaviour)
        if isinstance(behaviour, Exception):
            raise behaviour
        return behaviour or FakeCommandResult(stdout="ok")

    async def connect(self, pid, timeout=None, request_timeout=None):
        self._sandbox.connect_calls.append({"pid": pid, "timeout": timeout, "request_timeout": request_timeout})
        if self._sandbox.connect_error is not None:
            raise self._sandbox.connect_error
        return FakeCommandHandle(pid, self._sandbox.wait_outcomes, self._sandbox.exec_behaviour)


class FakeFiles:
    def __init__(self, sandbox: "FakeSandbox") -> None:
        self._sandbox = sandbox

    async def write(self, path, data, **kwargs):
        _reject_connection_params("Filesystem.write", kwargs)
        self._sandbox.file_write_calls.append({"path": path, "data": data, **kwargs})
        self._sandbox.files_written[path] = data
        return None

    async def read(self, path, **kwargs):
        _reject_connection_params("Filesystem.read", kwargs)
        if path not in self._sandbox.files_written:
            raise FakeSandboxNotFound(path)
        data = self._sandbox.files_written[path]
        return data if isinstance(data, bytes) else str(data).encode()


class FakeSdkError(Exception):
    """Shaped like the SDK's SandboxException: carries the HTTP status of the response that produced it."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class FakeUnreachable(FakeTimeout):
    """Like the SDK's SandboxUnreachableException, a TimeoutException subclass."""


class FakeSnapshotPaginator:
    def __init__(self, pages: list[list]) -> None:
        self._pages = list(pages)

    @property
    def has_next(self) -> bool:
        return bool(self._pages)

    async def next_items(self):
        return self._pages.pop(0)


class FakeSandbox:
    instances: list["FakeSandbox"] = []
    # snapshot id -> {"names": [...], "sandbox_id": ...}; ids starting "missing" fail create as not found.
    snapshots: dict[str, dict] = {}
    delete_snapshot_calls: list[str] = []
    delete_snapshot_outcomes: list[object] = []

    def __init__(self, sandbox_id: str = "sbx-1", **create_kwargs) -> None:
        self.sandbox_id = sandbox_id
        self.create_kwargs = create_kwargs
        self.exec_calls: list[dict] = []
        self.file_write_calls: list[dict] = []
        self.files_written: dict[str, object] = {}
        self.killed = False
        self.kill_calls: list[dict] = []
        self.kill_outcomes: list[object] = []
        self.running = True
        self.paused = False
        self.pause_calls: list[dict] = []
        self.exec_behaviour = None
        self.pid = 4242
        self.wait_outcomes: list = []
        self.connect_calls: list[dict] = []
        self.connect_error = None
        self.commands = FakeCommands(self)
        self.files = FakeFiles(self)
        self.connection_config = types.SimpleNamespace(request_timeout=create_kwargs.get("request_timeout"))
        self.snapshot_names: list[str | None] = []
        self.set_timeout_calls: list[int] = []
        self.set_timeout_outcomes: list[object] = []
        FakeSandbox.instances.append(self)

    @classmethod
    async def create(cls, **kwargs):
        template = kwargs.get("template", "")
        if template.startswith("missing-typed"):
            raise FakeSandboxNotFound(f"template {template} not found")
        if template.startswith("missing-bad-request"):
            # AgentENV answers a template or snapshot id it does not have with HTTP 400.
            raise FakeSdkError(f"400: template {template} not found", status_code=400)
        if template.startswith("invalid"):
            raise FakeSdkError("400: invalid metadata", status_code=400)
        if template.startswith("missing"):
            # AgentENV's plain-text 404, which the SDK raises with no message but the status.
            raise FakeSdkError("404: b'template not found'", status_code=404)
        return cls(**kwargs)

    async def create_snapshot(self, name=None, **kwargs):
        _reject_connection_params("Sandbox.create_snapshot", kwargs)
        self.snapshot_names.append(name)
        snapshot_id = f"tmpl{len(FakeSandbox.snapshots) + 1}:default"
        names = [f"team-slug/{name}:default"] if name else []
        FakeSandbox.snapshots[snapshot_id] = {"names": names, "sandbox_id": self.sandbox_id}
        return types.SimpleNamespace(snapshot_id=snapshot_id, names=names)

    async def set_timeout(self, timeout, **kwargs):
        _reject_connection_params("Sandbox.set_timeout", kwargs)
        self.set_timeout_calls.append(timeout)
        if self.set_timeout_outcomes:
            outcome = self.set_timeout_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome

    @classmethod
    async def delete_snapshot(cls, snapshot_id, **kwargs):
        cls.delete_snapshot_calls.append(snapshot_id)
        if cls.delete_snapshot_outcomes:
            outcome = cls.delete_snapshot_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
        return cls.snapshots.pop(snapshot_id, None) is not None

    @classmethod
    def list_snapshots(cls, **kwargs):
        infos = [
            types.SimpleNamespace(snapshot_id=snapshot_id, names=list(entry["names"]))
            for snapshot_id, entry in cls.snapshots.items()
        ]
        # Two pages, to exercise pagination.
        return FakeSnapshotPaginator([infos[:1], infos[1:]] if len(infos) > 1 else [infos])

    @classmethod
    async def connect(cls, sandbox_id, **kwargs):
        return cls(sandbox_id=sandbox_id, **kwargs)

    async def is_running(self, **kwargs):
        _reject_connection_params("Sandbox.is_running", kwargs)
        return self.running

    async def pause(self, **kwargs: object) -> bool:
        self.pause_calls.append(kwargs)
        was_paused = self.paused
        self.paused = True
        return not was_paused

    async def get_info(self, **kwargs: object) -> types.SimpleNamespace:
        _reject_connection_params("Sandbox.get_info", kwargs)
        if not self.running:
            raise FakeSandboxNotFound(self.sandbox_id)
        return types.SimpleNamespace(state="paused" if self.paused else "running")

    async def kill(self, **kwargs):
        self.kill_calls.append(kwargs)
        if self.kill_outcomes:
            outcome = self.kill_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            if outcome is False:
                return False
        self.killed = True
        return True


def _fake_sdk() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        AsyncSandbox=FakeSandbox,
        ConnectionConfig=FakeConnectionConfig,
        api=types.SimpleNamespace(client_async=types.SimpleNamespace(get_api_client=FakeApiClient)),
        SandboxNotFoundException=FakeSandboxNotFound,
        NotFoundException=FakeSandboxNotFound,
        TimeoutException=FakeTimeout,
        RateLimitException=FakeRateLimit,
        CommandExitException=FakeCommandExit,
        SandboxUnreachableException=FakeUnreachable,
        AuthenticationException=type("FakeAuth", (Exception,), {}),
        InvalidArgumentException=type("FakeInvalid", (Exception,), {}),
    )


def _fake_sdk_module() -> types.ModuleType:
    module = types.ModuleType("e2b")
    module.__dict__.update(vars(_fake_sdk()))
    return module


@pytest.fixture(autouse=True)
def fake_e2b_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeSandbox.instances.clear()
    FakeSandbox.snapshots.clear()
    FakeSandbox.delete_snapshot_calls.clear()
    FakeSandbox.delete_snapshot_outcomes.clear()
    monkeypatch.setattr(e2b_provider, "KILL_RECHECK_DELAY_S", 0.0)
    FakeConnectionConfig.integrations.clear()
    FakeApiClient.calls.clear()
    FakeApiClient.get_calls.clear()
    # Most tests model a sandbox past its new-sandbox grace period; _with_grace() opts a test back in.
    monkeypatch.setattr(E2BProvider, "_start_grace", lambda self, sandbox_id: None)
    monkeypatch.setattr(e2b_provider, "NEW_SANDBOX_RETRY_S", 0.0)
    monkeypatch.setattr(e2b_provider, "_resource_warning_logged", False)
    monkeypatch.setattr(FakeApiClient, "get_response", FakeHttpResponse(200, {"state": "running"}))
    monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", _fake_sdk)


def _spec(**kwargs) -> SandboxSpec:
    return SandboxSpec(**kwargs)


_REAL_START_GRACE = E2BProvider._start_grace


def _with_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give new sandboxes their grace period (``operations.new_sandbox_grace_s``), as outside these tests."""
    monkeypatch.setattr(E2BProvider, "_start_grace", _REAL_START_GRACE)


_NETWORK = {"deny_out": ["0.0.0.0/0"], "allow_out": ["pypi.org", "deb.debian.org"]}


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------


def test_provider_is_registered_as_builtin() -> None:
    assert get_provider_class("e2b") is E2BProvider
    assert E2BProvider.name == "e2b"
    assert e2b_pkg.E2BProvider is E2BProvider


def test_sdk_install_contract_matches_package_metadata_and_guidance() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    with (repo_root / "pyproject.toml").open("rb") as source:
        dependencies = tomllib.load(source)["project"]["optional-dependencies"]["sandbox"]

    assert e2b_sdk.E2B_SDK_CONSTRAINT in dependencies
    provider_dir = repo_root / "nemo_gym/sandbox/providers/e2b"
    for relative_path in ("README.md", "configs/e2b.yaml"):
        assert e2b_sdk.E2B_SDK_CONSTRAINT in (provider_dir / relative_path).read_text(encoding="utf-8")


async def test_runtime_loader_sets_integration_once_per_sdk_module(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk_module = _fake_sdk_module()
    configured_transports = []
    monkeypatch.setitem(sys.modules, "e2b", sdk_module)
    monkeypatch.setattr(e2b_sdk, "_CONFIGURED_SDK_MODULES", {})
    monkeypatch.setattr(e2b_sdk, "_configure_async_http", lambda: configured_transports.append(True))
    monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", _REAL_PROVIDER_REQUIRE_E2B_SDK)

    provider = E2BProvider(create={"template": "base"})
    handle = await provider.create(_spec())
    assert await provider.status(handle) is SandboxStatus.RUNNING

    assert FakeConnectionConfig.integrations == [f"nemo-gym/{nemo_gym_version}"]
    assert configured_transports == [True]


@pytest.mark.parametrize("configured", [False, True])
async def test_runtime_loader_routes_e2b_httpx_through_global_aiohttp(
    monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    import httpx

    from nemo_gym.sandbox.providers._http_transport import GymAiohttpTransport

    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", None)
    if configured:
        monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "{}")
    else:
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)

    sdk_module = _fake_sdk_module()
    sdk_module.__path__ = []
    api_module = types.ModuleType("e2b.api")
    api_module.__path__ = []
    client_async_module = types.ModuleType("e2b.api.client_async")
    client_async_module.limits = httpx.Limits(max_connections=10)
    client_async_module.connection_retries = 2
    client_async_module.get_transport = lambda config, http2=True: object()
    client_async_module.get_envd_transport = lambda config, http2=True: object()
    original_control_transport = client_async_module.get_transport
    original_envd_transport = client_async_module.get_envd_transport
    sandbox_async_module = types.ModuleType("e2b.sandbox_async")
    sandbox_async_module.__path__ = []
    sandbox_main_module = types.ModuleType("e2b.sandbox_async.main")
    sandbox_main_module.get_transport = client_async_module.get_envd_transport

    sdk_module.api = api_module
    sdk_module.sandbox_async = sandbox_async_module
    api_module.client_async = client_async_module
    sandbox_async_module.main = sandbox_main_module
    for name, module in {
        "e2b": sdk_module,
        "e2b.api": api_module,
        "e2b.api.client_async": client_async_module,
        "e2b.sandbox_async": sandbox_async_module,
        "e2b.sandbox_async.main": sandbox_main_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(e2b_sdk, "_CONFIGURED_SDK_MODULES", {})

    e2b_sdk.require_e2b_sdk("Testing the e2b provider")
    if not configured:
        assert client_async_module.get_transport is original_control_transport
        assert sandbox_main_module.get_transport is original_envd_transport
        return
    config = types.SimpleNamespace(proxy=None)
    control_transport = client_async_module.get_transport(config)
    envd_transport = sandbox_main_module.get_transport(config)

    assert isinstance(control_transport, GymAiohttpTransport)
    assert isinstance(envd_transport, GymAiohttpTransport)
    # E2B 2.62 builds envd health-probe and streaming clients with these keywords.
    assert isinstance(
        client_async_module.get_transport(config, for_streaming=True, http_version="1.1", retry_connect=False),
        GymAiohttpTransport,
    )
    proxy = httpx.Proxy("http://proxy.example:8080", auth=("user", "password"))
    assert client_async_module.get_transport(types.SimpleNamespace(proxy=proxy)).proxy is proxy
    assert str(client_async_module.get_transport(types.SimpleNamespace(proxy="http://proxy.example")).proxy.url) == (
        "http://proxy.example"
    )
    with pytest.raises(ValueError, match="HTTP or HTTPS proxy"):
        client_async_module.get_transport(types.SimpleNamespace(proxy="socks5h://proxy.example:1080"))


def test_loader_reports_missing_optional_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "e2b", None)

    with pytest.raises(ImportError, match=r"pip install 'e2b>=2\.46\.0,<2\.51\.0'"):
        e2b_sdk.require_e2b_sdk("Testing the e2b provider")


async def test_real_sdk_user_agent_and_call_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    e2b = pytest.importorskip("e2b", reason="e2b optional sandbox dependency is not installed")
    from e2b.api import client_async
    from e2b.sandbox_async import main as sandbox_async

    from nemo_gym.sandbox.providers._http_transport import GymAiohttpTransport

    monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "{}")
    monkeypatch.setattr(e2b_sdk, "_CONFIGURED_SDK_MODULES", {})

    assert version("e2b") in Requirement(e2b_sdk.E2B_SDK_CONSTRAINT).specifier
    assert set(_API_PARAM_KEYS) <= set(e2b.ApiParams.__annotations__)

    e2b_sdk.require_e2b_sdk("Testing the e2b provider")
    connection = e2b.ConnectionConfig()
    products = connection.headers["User-Agent"].split()
    assert f"nemo-gym/{nemo_gym_version}" in products
    envd_client = sandbox_async.get_envd_api(connection, "https://sandbox.example")
    # The REST create path posts through the SDK's API client.
    api_client = client_async.get_api_client(
        e2b.ConnectionConfig(api_key="k", api_url="http://gw:8080", api_headers={"Authorization": "Bearer t"})
    ).get_async_httpx_client()
    assert str(api_client.base_url) == "http://gw:8080"
    assert (api_client.headers["X-API-KEY"], api_client.headers["Authorization"]) == ("k", "Bearer t")
    # E2B 2.62+ wraps the API client's transport in its response-retry transport.
    api_transport = getattr(api_client._transport, "transport", api_client._transport)
    for transport in (client_async.get_transport(connection), envd_client._transport, api_transport):
        assert isinstance(transport, GymAiohttpTransport)
    await envd_client.aclose()
    await api_client.aclose()

    inspect.signature(e2b.AsyncSandbox.create).bind(
        template="base",
        timeout=60,
        request_timeout=30,
        envs={},
        metadata={},
        secure=True,
        allow_internet_access=True,
        network={"allow_out": ["pypi.org"], "deny_out": ["0.0.0.0/0"]},
        lifecycle={"on_timeout": "pause", "auto_resume": True},
    )
    inspect.signature(e2b.AsyncSandbox.connect).bind("sbx-existing", timeout=60, request_timeout=30)
    inspect.signature(e2b.AsyncSandbox.kill).bind(
        object(),
        **dict.fromkeys(_API_PARAM_KEYS),
        request_timeout=30,
    )
    # AsyncSandbox.kill(sandbox_id, ...) called on the class dispatches here.
    inspect.signature(e2b.AsyncSandbox._cls_kill).bind("sbx-id", **dict.fromkeys(_API_PARAM_KEYS), request_timeout=30)
    # get_info/pause take **ApiParams, so signature().bind() accepts any keyword; check the key itself.
    assert "request_timeout" in e2b.ApiParams.__annotations__
    # True until e2b 2.6x; None since ``mode`` replaced it (the API then defaults to a full memory snapshot).
    assert inspect.signature(e2b.AsyncSandbox.pause).parameters["keep_memory"].default in (True, None)
    assert e2b.ConnectionConfig(request_timeout=7).request_timeout == 7
    inspect.signature(e2b.AsyncSandbox.get_info).bind(object(), request_timeout=30)
    if hasattr(e2b.AsyncSandbox, "create_snapshot"):
        # The snapshot and lease calls (absent from e2b releases before snapshots shipped).
        inspect.signature(e2b.AsyncSandbox.create).bind(template="t", network={"deny_out": ["0.0.0.0/0"]})
        inspect.signature(e2b.AsyncSandbox.create_snapshot).bind(object(), None, request_timeout=30)
        inspect.signature(e2b.AsyncSandbox.set_timeout).bind(object(), 60, request_timeout=30)
        inspect.signature(e2b.AsyncSandbox.delete_snapshot).bind("tmpl:default", **dict.fromkeys(_API_PARAM_KEYS))
        # Called on the class it dispatches to the class variant, whose signature introspection does not show.
        inspect.signature(e2b.AsyncSandbox._cls_list_snapshots).bind(**dict.fromkeys(_API_PARAM_KEYS))
        info = e2b.SnapshotInfo(snapshot_id="tmpl:default", names=["team/ng-x:default"])
        assert (info.snapshot_id, info.names) == ("tmpl:default", ["team/ng-x:default"])
    inspect.signature(e2b.AsyncTemplate.exists).bind("base")
    inspect.signature(e2b.AsyncTemplate.build).bind(
        object(),
        name="base",
        cpu_count=2,
        memory_mb=1024,
    )


async def test_real_sdk_pause_resume_and_status_use_only_the_control_plane(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real SDK parses states into ``SandboxState`` enums and maps 409 to False; pin both."""
    e2b = pytest.importorskip("e2b", reason="e2b optional sandbox dependency is not installed")
    import httpx
    from e2b.api import client_async

    state = {"value": "running"}
    requests: list[tuple[str, str, bytes]] = []
    record = {"sandboxID": "sbx-1", "templateID": "base", "clientID": "c", "envdVersion": "0.4.0"}

    def handler(request: httpx.Request) -> httpx.Response:
        # e2b 2.6x connects through /v2/sandboxes/{id}/connect.
        path = request.url.path.removeprefix("/v2")
        requests.append((request.method, path, request.content))
        if path == "/sandboxes/sbx-1/pause":
            if state["value"] == "paused":
                return httpx.Response(409, json={"code": 409, "message": "already paused"})
            state["value"] = "paused"
            return httpx.Response(204)
        if path == "/sandboxes/sbx-1/connect":
            state["value"] = "running"
            return httpx.Response(200, json=record)
        detail = {"cpuCount": 1, "memoryMB": 512, "diskSizeMB": 1024, "state": state["value"]}
        times = {"startedAt": "2026-01-01T00:00:00Z", "endAt": "2026-01-01T01:00:00Z"}
        return httpx.Response(200, json={**record, **detail, **times})

    # envd HTTP clients also take get_transport; get_envd_transport is the older SDKs' alias, which newer ones lack.
    for factory in ("get_transport", "get_envd_transport"):
        monkeypatch.setattr(client_async, factory, lambda *args, **kwargs: httpx.MockTransport(handler), raising=False)
    monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", lambda: e2b)
    provider = E2BProvider(connection={"api_key": "k", "api_url": "http://api.test"}, create={"template": "base"})

    handle = await provider.connect({"sandbox_id": "sbx-1"})
    requests.clear()
    assert await provider.status(handle) is SandboxStatus.RUNNING
    await provider.pause(handle)
    with pytest.raises(RuntimeError, match="refused pause with 409"):  # A 409 is never confirmed as paused.
        await provider.pause(handle)
    assert await provider.status(handle) is SandboxStatus.PAUSED
    await provider.resume(handle)
    assert await provider.status(handle) is SandboxStatus.RUNNING

    # No envd request (an is_running health check would add GET /health): don't wake a paused guest.
    assert [(method, path) for method, path, _ in requests] == [
        ("GET", "/sandboxes/sbx-1"),
        ("POST", "/sandboxes/sbx-1/pause"),
        ("POST", "/sandboxes/sbx-1/pause"),
        ("GET", "/sandboxes/sbx-1"),
        ("POST", "/sandboxes/sbx-1/connect"),
        ("GET", "/sandboxes/sbx-1"),
    ]
    assert json.loads(requests[4][2]) == {"timeout": 3600}


# --------------------------------------------------------------------------
# Template resolution -- E2B starts from an alias, not a registry reference
# --------------------------------------------------------------------------


class TestTemplateResolution:
    async def test_provider_options_template_wins(self) -> None:
        provider = E2BProvider(create={"template": "fallback"})
        handle = await provider.create(_spec(image="also-valid", provider_options={"template": "chosen"}))
        assert handle.raw.create_kwargs["template"] == "chosen"

    async def test_template_map_translates_registry_reference(self) -> None:
        provider = E2BProvider(create={"template_map": {"ghcr.io/acme/task:1.0": "acme-task"}})
        handle = await provider.create(_spec(image="ghcr.io/acme/task:1.0"))
        assert handle.raw.create_kwargs["template"] == "acme-task"

    async def test_image_used_directly_when_already_an_alias(self) -> None:
        provider = E2BProvider()
        handle = await provider.create(_spec(image="build-cython-ext__c9fba49d4bd3"))
        assert handle.raw.create_kwargs["template"] == "build-cython-ext__c9fba49d4bd3"

    async def test_falls_back_to_configured_template(self) -> None:
        provider = E2BProvider(create={"template": "base-template"})
        handle = await provider.create(_spec())
        assert handle.raw.create_kwargs["template"] == "base-template"

    async def test_registry_reference_without_mapping_does_not_use_fallback(self) -> None:
        # Silently starting the wrong template would corrupt a benchmark run,
        # so an unmappable image must fail loudly.
        provider = E2BProvider(create={"template": "fallback"})
        with pytest.raises(E2BCreateError, match="template_map"):
            await provider.create(_spec(image="ghcr.io/acme/task:1.0"))
        assert FakeSandbox.instances == []

    async def test_no_template_at_all_raises(self) -> None:
        provider = E2BProvider()
        with pytest.raises(E2BCreateError, match="No E2B template"):
            await provider.create(_spec())


# --------------------------------------------------------------------------
# Resources -- fixed at template build time, must not be dropped silently
# --------------------------------------------------------------------------


class TestResourceHandling:
    async def test_resource_request_warns_once_per_process(self, caplog) -> None:
        provider = E2BProvider(create={"template": "base"})
        with caplog.at_level("WARNING"):
            await provider.create(
                _spec(
                    resources={
                        "cpu": 8,
                        "memory_mib": 16384,
                        "disk_gib": 100,
                        "gpu": 1,
                        "gpu_type": "H100",
                    }
                )
            )
            await provider.create(_spec(resources={"cpu": 8}))
            await E2BProvider(create={"template": "other"}).create(_spec(resources={"cpu": 8}))
        warnings = [r for r in caplog.records if "fixes sandbox resources" in r.message]
        assert len(warnings) == 1 and "Later templates are logged at DEBUG" in warnings[0].message
        for detail in ("cpu=8", "memory_mib=16384", "disk_gib=100", "gpu=1", "gpu_type=H100"):
            assert detail in warnings[0].message

    @pytest.mark.parametrize(
        "resources",
        [
            {"cpu": 1},
            {"memory_mib": 1024},
            {"disk_gib": 10},
            {"gpu": 1},
            {"gpu_type": "H100"},
        ],
    )
    async def test_strict_resources_rejects_every_resource(self, resources: dict[str, object]) -> None:
        provider = E2BProvider(create={"template": "base", "strict_resources": True})
        with pytest.raises(E2BCreateError, match="fixes sandbox resources"):
            await provider.create(_spec(resources=resources))
        assert FakeSandbox.instances == []

    async def test_scheduling_resource_requests_warn_instead_of_failing(self, caplog) -> None:
        provider = E2BProvider(create={"template": "base"})
        with caplog.at_level("WARNING"):
            await provider.create(_spec(provider_options={"resource_requests": {"cpu": 0.5, "memory_mib": 2048}}))
        warnings = [r for r in caplog.records if "fixes sandbox resources" in r.message]
        assert len(warnings) == 1
        assert "resource_requests.cpu=0.5" in warnings[0].message
        assert "resource_requests.memory_mib=2048" in warnings[0].message
        assert len(FakeSandbox.instances) == 1

    async def test_strict_resources_rejects_scheduling_resource_requests(self) -> None:
        provider = E2BProvider(create={"template": "base", "strict_resources": True})
        with pytest.raises(E2BCreateError, match="fixes sandbox resources"):
            await provider.create(_spec(provider_options={"resource_requests": {"cpu": 0.5}}))
        assert FakeSandbox.instances == []

    async def test_limits_resource_requests_add_no_scheduling_warning(self, caplog) -> None:
        provider = E2BProvider(create={"template": "base"})
        with caplog.at_level("WARNING"):
            await provider.create(_spec(provider_options={"resource_requests": "limits"}))
        assert not [r for r in caplog.records if "fixes sandbox resources" in r.message]
        assert len(FakeSandbox.instances) == 1

    @pytest.mark.parametrize("requests", ["cpu=1", [], 0, False])
    async def test_invalid_resource_requests_are_rejected_before_create(self, requests: object) -> None:
        provider = E2BProvider(create={"template": "base"})
        with pytest.raises(TypeError, match="resource_requests"):
            await provider.create(_spec(provider_options={"resource_requests": requests}))
        assert FakeSandbox.instances == []

    async def test_no_warning_without_resource_request(self, caplog) -> None:
        provider = E2BProvider(create={"template": "base"})
        with caplog.at_level("WARNING"):
            await provider.create(_spec())
        assert not [r for r in caplog.records if "fixes sandbox resources" in r.message]


# --------------------------------------------------------------------------
# Connection params are connection-scoped, not per-call
# --------------------------------------------------------------------------


class TestConnectionParamScoping:
    """Only create/connect/kill open a connection and accept ``ApiParams``.

    ``commands.run``, ``files.*`` and ``is_running`` run against an
    already-connected sandbox and take ``request_timeout`` only. Passing them
    the full set raises ``TypeError: Commands.run() got an unexpected keyword
    argument 'api_key'`` -- which aborted every trial of a benchmark run at the
    first exec, since the sandbox had already been created successfully.
    """

    @staticmethod
    def _provider() -> E2BProvider:
        return E2BProvider(
            connection={"api_key": "k", "api_url": "http://gw:8080", "request_timeout_s": 30.0},
            create={"template": "base"},
        )

    async def test_exec_passes_only_request_timeout(self) -> None:
        provider = self._provider()
        handle = await provider.create(_spec())
        await provider.exec(handle, "echo hi")
        kwargs = handle.raw.exec_calls[0]
        assert not set(kwargs) & set(_API_PARAM_KEYS), "connection params must not reach commands.run"
        assert kwargs["request_timeout"] == 30.0

    async def test_file_and_status_calls_do_not_leak_connection_params(self) -> None:
        provider = self._provider()
        handle = await provider.create(_spec())
        # Each of these would raise TypeError from the fake (as the real SDK does).
        await provider.write_file(handle, "/tmp/f", b"data")
        assert await provider.read_file(handle, "/tmp/f") == b"data"
        assert await provider.status(handle) is SandboxStatus.RUNNING

    async def test_command_and_request_timeouts_are_independent(self) -> None:
        # In E2B 2.36 request_timeout bounds opening the command stream, while
        # timeout bounds the running output stream/wait, not the remote process.
        provider = E2BProvider(
            connection={"api_key": "k", "request_timeout_s": 30.0},
            create={"template": "base"},
        )
        handle = await provider.create(_spec())
        await provider.exec(handle, "make -j8", timeout_s=1800)
        kwargs = handle.raw.exec_calls[0]
        assert kwargs["timeout"] == 1800.0
        assert kwargs["request_timeout"] == 30.0

    async def test_exec_request_timeout_override_is_honoured(self) -> None:
        provider = E2BProvider(
            connection={"request_timeout_s": 30.0},
            create={"template": "base"},
            exec={"request_timeout_s": 900.0},
        )
        handle = await provider.create(_spec())
        await provider.exec(handle, "sleep 1", timeout_s=60)
        assert handle.raw.exec_calls[0]["request_timeout"] == 900.0

    async def test_untimed_command_keeps_the_connection_request_timeout(self) -> None:
        provider = E2BProvider(
            connection={"request_timeout_s": 30.0},
            create={"template": "base"},
            exec={"default_timeout_s": None},
        )
        handle = await provider.create(_spec())
        await provider.exec(handle, "sleep forever")
        kwargs = handle.raw.exec_calls[0]
        assert kwargs["timeout"] is None
        assert kwargs["request_timeout"] == 30.0

    async def test_create_still_receives_full_connection_params(self) -> None:
        # The narrowing must not strip params from the call that needs them.
        provider = self._provider()
        handle = await provider.create(_spec())
        assert handle.raw.create_kwargs["api_key"] == "k"
        assert handle.raw.create_kwargs["api_url"] == "http://gw:8080"


# --------------------------------------------------------------------------
# Background exec -- survive a lost output stream
# --------------------------------------------------------------------------


class TestBackgroundExec:
    """A dropped stream must not destroy a command that is still running.

    `run(background=True)` returns once the process has started, so the command
    outlives the stream carrying its output and can be reattached by pid.
    """

    @staticmethod
    def _provider(**exec_opts) -> E2BProvider:
        opts = {"background": True, **exec_opts}
        return E2BProvider(create={"template": "base"}, exec=opts)

    async def test_on_by_default(self) -> None:
        # Matches Harbor's own e2b environment, which always dispatches with
        # background=True.
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        await provider.exec(handle, "echo hi")
        assert handle.raw.exec_calls[0]["background"] is True

    async def test_can_be_turned_off(self) -> None:
        provider = E2BProvider(create={"template": "base"}, exec={"background": False})
        handle = await provider.create(_spec())
        await provider.exec(handle, "echo hi")
        assert "background" not in handle.raw.exec_calls[0]

    async def test_background_flag_is_sent(self) -> None:
        provider = self._provider()
        handle = await provider.create(_spec())
        result = await provider.exec(handle, "echo hi")
        assert handle.raw.exec_calls[0]["background"] is True
        assert result.return_code == 0

    async def test_lost_stream_is_reattached_by_pid(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Start, deadline base, then the reattach 5 s in.
        monotonic_values = iter([100.0, 100.0, 105.0])
        monkeypatch.setattr(e2b_provider, "monotonic", monotonic_values.__next__)
        provider = self._provider(request_timeout_s=75.0)
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [
            ConnectionError("peer closed connection without sending complete message body"),
            FakeCommandResult(stdout="finished", exit_code=0),
        ]
        result = await provider.exec(handle, "make -j8", timeout_s=60)
        assert handle.raw.connect_calls == [{"pid": 4242, "timeout": 55.0, "request_timeout": 55.0}]
        assert result.return_code == 0
        assert result.stdout == "finished"

    async def test_reattach_preserves_output_received_before_disconnect(self) -> None:
        provider = self._provider()
        handle = await provider.create(_spec())
        stream_error = ConnectionError("stream lost")
        stream_error.stdout = "before-out\n"
        stream_error.stderr = "before-err\n"
        handle.raw.wait_outcomes = [
            stream_error,
            FakeCommandResult(stdout="after-out\n", stderr="after-err\n", exit_code=0),
        ]

        result = await provider.exec(handle, "make -j8")

        assert result.stdout == "before-out\nafter-out\n"
        assert result.stderr == "before-err\nafter-err\n"

    async def test_lost_stream_does_not_reattach_after_deadline(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Start, deadline base, then the reattach check and the timeout report after the deadline.
        monotonic_values = iter([100.0, 100.0, 161.0, 161.0])
        monkeypatch.setattr(e2b_provider, "monotonic", monotonic_values.__next__)
        provider = self._provider()
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [ConnectionError("stream lost")]

        result = await provider.exec(handle, "make -j8", timeout_s=60)

        assert (result.return_code, result.error_type) == (124, "timeout")
        assert handle.raw.connect_calls == []

    async def test_reattach_recovers_the_real_exit_code(self) -> None:
        provider = self._provider()
        handle = await provider.create(_spec())
        stream_error = ConnectionError("stream lost")
        stream_error.stdout = "before-out\n"
        stream_error.stderr = "before-err\n"
        handle.raw.wait_outcomes = [
            stream_error,
            FakeCommandExit(7, stdout="after-out\n", stderr="after-err\n"),
        ]
        result = await provider.exec(handle, "false")
        assert result.return_code == 7
        assert result.stdout == "before-out\nafter-out\n"
        assert result.stderr == "before-err\nafter-err\n"

    async def test_reattach_attempts_are_bounded(self) -> None:
        provider = self._provider(reconnect_attempts=2)
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [ConnectionError("a"), ConnectionError("b"), ConnectionError("c")]
        with pytest.raises(ConnectionError):
            await provider.exec(handle, "sleep 1")
        assert len(handle.raw.connect_calls) == 2

    async def test_non_zero_exit_is_not_treated_as_a_lost_stream(self) -> None:
        provider = self._provider()
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [FakeCommandExit(3, stdout="out", stderr="err")]
        result = await provider.exec(handle, "false")
        assert result.return_code == 3
        assert handle.raw.connect_calls == [], "a real exit must not trigger a reattach"

    async def test_a_timeout_before_the_deadline_reattaches_with_the_remaining_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # E2B reports a dropped stream as a TimeoutException; the command keeps running in the sandbox.
        clock = iter([100.0, 100.0, 1100.0, 1100.0])  # exec start, run start, the timeout check, the reattach budget
        monkeypatch.setattr(e2b_provider, "monotonic", lambda: next(clock))
        provider = self._provider()
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [FakeTimeout("Request timed out"), FakeCommandResult(stdout="done")]
        result = await provider.exec(handle, "opencode run", timeout_s=8490)
        assert (result.return_code, result.stdout) == (0, "done")
        [reattach] = handle.raw.connect_calls
        assert reattach["pid"] == handle.raw.pid and reattach["timeout"] == pytest.approx(7490)

    async def test_an_unreachable_stream_reattaches(self) -> None:
        provider = self._provider()
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [FakeUnreachable("could not be reached"), FakeCommandResult(stdout="done")]
        result = await provider.exec(handle, "opencode run", timeout_s=60)
        assert result.return_code == 0 and len(handle.raw.connect_calls) == 1

    async def test_process_gone_reports_the_original_failure(self) -> None:
        # connect() raises not-found once the command has exited, so a command
        # that finishes during the gap cannot be recovered; the transport
        # failure is the useful error to surface.
        provider = self._provider()
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [ConnectionError("stream lost")]
        handle.raw.connect_error = FakeSandboxNotFound("process with pid 4242 not found")
        with pytest.raises(ConnectionError, match="stream lost"):
            await provider.exec(handle, "quick")


# --------------------------------------------------------------------------
# Create / lifecycle
# --------------------------------------------------------------------------


class TestCreateAndLifecycle:
    async def test_spec_fields_map_onto_sdk_kwargs(self) -> None:
        provider = E2BProvider(
            connection={"api_key": "k", "api_url": "http://gw:8080", "request_timeout_s": 30.0},
            create={"template": "base", "allow_internet_access": False},
            attribution={"enabled": False},
        )
        handle = await provider.create(
            _spec(ttl_s=120, env={"FOO": "bar"}, metadata={"run": "1"}),
        )
        kwargs = handle.raw.create_kwargs
        assert kwargs["timeout"] == 120
        assert kwargs["envs"] == {"FOO": "bar"}
        assert kwargs["metadata"] == {"run": "1"}
        assert kwargs["allow_internet_access"] is False
        assert kwargs["api_key"] == "k"
        assert kwargs["api_url"] == "http://gw:8080"
        assert kwargs["request_timeout"] == 30.0
        assert handle.provider_name == "e2b"
        assert handle.sandbox_id == "sbx-1"

    async def test_ready_timeout_overrides_connection_request_timeout(self) -> None:
        provider = E2BProvider(
            connection={"request_timeout_s": 30.0},
            create={"template": "base"},
        )
        handle = await provider.create(_spec(ready_timeout_s=90))
        assert handle.raw.create_kwargs["request_timeout"] == 90.0

    @pytest.mark.parametrize("ready_timeout_s", [0, -1, float("nan"), float("inf"), True, "60"])
    async def test_invalid_ready_timeout_is_rejected_before_create(self, ready_timeout_s: object) -> None:
        provider = E2BProvider(create={"template": "base"})
        with pytest.raises(E2BCreateError, match="ready_timeout_s"):
            await provider.create(_spec(ready_timeout_s=ready_timeout_s))
        assert FakeSandbox.instances == []

    @pytest.mark.parametrize("ttl_s", [0, -1, float("nan"), float("inf"), True, "60"])
    async def test_invalid_ttl_is_rejected_before_create(self, ttl_s: object) -> None:
        provider = E2BProvider(create={"template": "base"})
        with pytest.raises(E2BCreateError, match="ttl_s"):
            await provider.create(_spec(ttl_s=ttl_s))
        assert FakeSandbox.instances == []

    async def test_entrypoint_is_rejected_before_create(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        with pytest.raises(E2BCreateError, match="entrypoint"):
            await provider.create(_spec(entrypoint=["python", "app.py"]))
        assert FakeSandbox.instances == []

    async def test_unknown_provider_options_are_rejected_before_create(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        with pytest.raises(ValueError, match="provider option"):
            await provider.create(_spec(provider_options={"template": "base", "unknown": True}))
        assert FakeSandbox.instances == []

    async def test_provider_create_leaves_spec_files_to_the_facade(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec(files={"/app/seed.txt": "hello"}))
        assert handle.raw.file_write_calls == []

    async def test_async_sandbox_uploads_spec_files_exactly_once(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        sandbox = await AsyncSandbox(
            provider,
            _spec(files={"/app/seed.txt": "hello"}),
        ).start()
        raw = FakeSandbox.instances[0]
        spec_writes = [call for call in raw.file_write_calls if call["path"] != _LOGIN_ENV_HOOK_PATH]
        assert spec_writes == [{"path": "/app/seed.txt", "data": b"hello"}]
        assert raw.files_written["/app/seed.txt"] == b"hello"
        await sandbox.stop()

    async def test_async_sandbox_cleans_up_when_spec_file_upload_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        provider = E2BProvider(create={"template": "base"})

        async def fail_upload(handle, source_path, target_path):
            raise RuntimeError("upload failed")

        monkeypatch.setattr(provider, "upload_file", fail_upload)

        with pytest.raises(RuntimeError, match="upload failed"):
            await AsyncSandbox(
                provider,
                _spec(files={"/app/seed.txt": "hello"}),
            ).start()

        raw = FakeSandbox.instances[0]
        assert raw.killed is True
        assert len(raw.kill_calls) == 1

    async def test_create_failure_is_wrapped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def boom(**kwargs):
            raise RuntimeError("gateway exploded")

        monkeypatch.setattr(FakeSandbox, "create", boom)
        provider = E2BProvider(create={"template": "base"}, operations={"retries": 0})
        with pytest.raises(E2BCreateError, match="gateway exploded"):
            await provider.create(_spec())

    async def test_the_default_rule_denies_all_egress_but_its_hosts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(network_policy, "model_server_hosts", lambda: ["10.0.0.7"])

        async def created(create: dict[str, object], **spec: object) -> tuple[object, object]:
            handle = await E2BProvider(create={"template": "base", **create}).create(_spec(**spec))
            return handle.raw.create_kwargs["allow_internet_access"], handle.raw.create_kwargs.get("network")

        deny = ["0.0.0.0/0"]
        assert await created({}) == (False, {"deny_out": deny, "allow_out": ["10.0.0.7"]})
        assert await created({"allowed_hosts": ["pypi.org"]}) == (
            False,
            {"deny_out": deny, "allow_out": ["10.0.0.7", "pypi.org"]},
        )
        hosts_only = {"network_rule": "hosts_only", "allowed_hosts": ["pypi.org"]}
        assert await created(hosts_only) == (False, {"deny_out": deny, "allow_out": ["pypi.org"]})
        assert await created({"network_rule": "no_network"}) == (False, {"deny_out": deny, "allow_out": []})
        assert await created({"network_rule": "inherit"}) == (True, None)

        # A sandbox's own policy is used as given.
        own = {"defaultAction": "deny", "egress": []}
        assert await created({}, provider_options={"network_policy": own}) == (
            False,
            {"deny_out": deny, "allow_out": []},
        )

    async def test_the_default_rule_allows_no_host_without_a_model_server(self) -> None:
        handle = await E2BProvider(create={"template": "base"}).create(_spec())
        assert handle.raw.create_kwargs["allow_internet_access"] is False
        assert handle.raw.create_kwargs["network"] == {"deny_out": ["0.0.0.0/0"], "allow_out": []}

    @pytest.mark.parametrize("rule", [None, "model_only", "no_network", "inherit"])
    async def test_an_explicit_allow_internet_access_takes_priority_over_the_rule(
        self, monkeypatch: pytest.MonkeyPatch, rule: str | None
    ) -> None:
        monkeypatch.setattr(network_policy, "model_server_hosts", lambda: ["10.0.0.7"])
        rule_setting = {} if rule is None else {"network_rule": rule}

        opened = {"template": "base", "allow_internet_access": True, **rule_setting}
        handle = await E2BProvider(create=opened).create(_spec())
        assert handle.raw.create_kwargs["allow_internet_access"] is True
        assert "network" not in handle.raw.create_kwargs

        # false denies all egress: the rule's hosts, the model servers included, are not added.
        closed = {"template": "base", "allow_internet_access": False, **rule_setting}
        handle = await E2BProvider(create=closed).create(_spec())
        assert handle.raw.create_kwargs["allow_internet_access"] is False
        assert "network" not in handle.raw.create_kwargs

    async def test_an_operators_own_network_is_used_as_written_in_place_of_the_rule(self) -> None:
        handle = await E2BProvider(create={"template": "base", "network": _NETWORK}).create(_spec())
        assert handle.raw.create_kwargs["allow_internet_access"] is True
        assert handle.raw.create_kwargs["network"] == _NETWORK

    def test_an_invalid_default_network_is_refused(self) -> None:
        with pytest.raises(ValueError, match="create.network_rule must be one of"):
            E2BProvider(create={"template": "base", "network_rule": "model_and_tools"})
        with pytest.raises(ValueError, match="create.allowed_hosts must be a list"):
            E2BProvider(create={"template": "base", "allowed_hosts": "pypi.org"})

    async def test_extension_params_create_through_rest_api_then_connect(self) -> None:
        provider = E2BProvider(
            connection={"api_key": "secret-key", "api_url": "http://gw:8080", "request_timeout_s": 30.0},
            create={"template": "base", "network": _NETWORK, "custom_extension_params": {"sandbank": "all"}},
            attribution={"team": "t", "user": "u", "workload": "w", "run": "r"},
        )
        handle = await provider.create(
            _spec(ttl_s=120, ready_timeout_s=90, env={"FOO": "bar"}, metadata={"run": "1"}),
        )

        [call] = FakeApiClient.calls
        assert call["url"] == "/sandboxes"
        # The SDK's API client takes URL, auth headers and timeout from this config.
        assert call["config"] == {"api_key": "secret-key", "api_url": "http://gw:8080", "request_timeout": 90.0}
        assert call["json"] == {
            "templateID": "base",
            "timeout": 120,
            "secure": True,
            "allow_internet_access": True,
            "network": {"denyOut": ["0.0.0.0/0"], "allowOut": ["pypi.org", "deb.debian.org"]},
            "envVars": {"FOO": "bar"},
            "metadata": {
                "nemo-gym.nvidia.com/team": "t",
                "nemo-gym.nvidia.com/user": "u",
                "nemo-gym.nvidia.com/workload": "w",
                "nemo-gym.nvidia.com/run": "r",
                "run": "1",
            },
            "customExtensionParams": {"sandbank": "all"},
            "autoPause": False,
            "autoResume": {"enabled": False},
        }
        # Attached with connect (keeping the create timeout), not created twice.
        assert [sandbox.sandbox_id for sandbox in FakeSandbox.instances] == ["sbx-rest"]
        assert handle.sandbox_id == "sbx-rest"
        assert handle.raw.create_kwargs["timeout"] == 120
        assert handle.raw.create_kwargs["api_key"] == "secret-key"
        assert handle.raw.killed is False

    async def test_rest_create_failure_is_wrapped_and_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(FakeApiClient, "response", FakeHttpResponse(400, "unknown template"))
        provider = E2BProvider(
            create={"template": "base", "custom_extension_params": {"sandbank": "all"}},
            operations={"retries": 3, "retry_delay_s": 0},
        )
        with pytest.raises(E2BCreateError, match="HTTP 400: unknown template"):
            await provider.create(_spec())

        assert len(FakeApiClient.calls) == 1
        assert FakeSandbox.instances == []

    async def test_failed_connect_kills_the_created_sandbox(self, monkeypatch: pytest.MonkeyPatch) -> None:
        killed: list[str] = []

        async def connect(cls, sandbox_id, **kwargs):
            raise FakeTimeout("connect timed out")

        async def kill(sandbox_id, **kwargs):
            killed.append(sandbox_id)
            return True

        monkeypatch.setattr(FakeSandbox, "connect", classmethod(connect))
        monkeypatch.setattr(FakeSandbox, "kill", staticmethod(kill))
        provider = E2BProvider(create={"template": "base", "custom_extension_params": {"sandbank": "all"}})
        with pytest.raises(E2BCreateError, match="connect timed out"):
            await provider.create(_spec())

        assert killed == ["sbx-rest"]

    async def test_a_rest_create_cancelled_during_its_connect_through_a_cancel_scope_kills_the_sandbox(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # No SDK object and no lease exist yet, so nothing else would end the sandbox before its timeout. A kill
        # awaited in the cancelled create would end at its first suspension under an anyio cancel scope.
        connecting = asyncio.Event()
        killed: list[str] = []

        async def connect(cls, sandbox_id, **kwargs):
            connecting.set()
            await asyncio.Event().wait()

        async def kill(sandbox_id, **kwargs):
            await asyncio.sleep(0.05)
            killed.append(sandbox_id)
            return True

        monkeypatch.setattr(FakeSandbox, "connect", classmethod(connect))
        monkeypatch.setattr(FakeSandbox, "kill", staticmethod(kill))
        provider = E2BProvider(create={"template": "base", "custom_extension_params": {"sandbank": "all"}})
        async with anyio.create_task_group() as group:
            group.start_soon(provider.create, _spec())
            async with asyncio.timeout(10):
                await connecting.wait()
            group.cancel_scope.cancel()
        assert killed == [], "the kill is still running when the cancelled create returns"
        async with asyncio.timeout(10):
            await provider.aclose()
        assert killed == ["sbx-rest"]

    async def test_aclose_cancels_and_names_the_cleanup_it_gave_up_on(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(e2b_provider, "CLEANUP_DRAIN_TIMEOUT_S", 0.05)
        provider = E2BProvider(create={"template": "base"})

        async def never() -> None:
            await asyncio.Event().wait()

        provider._run_cleanup(never(), "e2b-abandoned-create-cleanup:sbx-stuck", provider._abandoned_creates)
        (task,) = provider._abandoned_creates
        with caplog.at_level("WARNING"):
            async with asyncio.timeout(10):
                await provider.aclose()
        assert task.cancelled() and provider._abandoned_creates == set()
        assert "e2b-abandoned-create-cleanup:sbx-stuck" in caplog.text

    async def test_expired_grace_periods_are_forgotten(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _with_grace(monkeypatch)
        provider = E2BProvider(create={"template": "base"}, operations={"new_sandbox_grace_s": 0.01})
        provider._start_grace("closed-elsewhere")
        await asyncio.sleep(0.05)
        provider._start_grace("sbx-new")
        # One never looked up again does not stay for the life of the process.
        assert set(provider._new_until) == {"sbx-new"}
        await provider.aclose()
        assert provider._new_until == {}

    async def test_status_and_close(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        assert await provider.status(handle) == SandboxStatus.RUNNING
        handle.raw.running = False
        assert await provider.status(handle) == SandboxStatus.STOPPED

        handle.raw.running = True
        sandbox = handle.raw
        await provider.close(handle)
        assert sandbox.killed is True
        assert handle.raw is None
        # Closing twice must not raise.
        await provider.close(handle)
        assert len(sandbox.kill_calls) == 1

    @pytest.mark.parametrize(
        "transient_error",
        [ConnectionError("connection reset"), FakeTimeout("request timed out")],
    )
    async def test_close_retries_transient_kill_errors(self, transient_error: Exception) -> None:
        provider = E2BProvider(
            create={"template": "base"},
            operations={"retries": 1, "retry_delay_s": 0},
        )
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [transient_error, True]

        await provider.close(handle)

        assert len(sandbox.kill_calls) == 2
        assert sandbox.killed is True
        assert handle.raw is None

    async def test_close_exhausted_failure_preserves_raw_handle(self) -> None:
        provider = E2BProvider(
            create={"template": "base"},
            operations={"retries": 1, "retry_delay_s": 0},
        )
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [ConnectionError("temporary"), ConnectionError("still unavailable")]

        with pytest.raises(ConnectionError, match="still unavailable"):
            await provider.close(handle)

        assert len(sandbox.kill_calls) == 2
        assert handle.raw is sandbox

    async def test_rate_limit_is_not_retried(self) -> None:
        provider = E2BProvider(
            create={"template": "base"},
            operations={"retries": 5, "retry_delay_s": 0},
        )
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [FakeRateLimit("429 resource exhausted"), True]

        with pytest.raises(FakeRateLimit, match="resource exhausted"):
            await provider.close(handle)

        assert len(sandbox.kill_calls) == 1
        assert handle.raw is sandbox

    async def test_close_false_result_clears_handle(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [False]
        sandbox.running = False  # the re-check confirms it is gone

        await provider.close(handle)

        assert sandbox.killed is False and len(sandbox.kill_calls) == 1
        assert handle.raw is None

    async def test_a_kill_that_found_nothing_is_repeated_when_the_sandbox_still_runs(self) -> None:
        """A gateway replica that has not seen the sandbox can answer "not found" for one that still runs."""
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [False, True]

        await provider.close(handle)

        assert sandbox.killed is True and len(sandbox.kill_calls) == 2
        assert handle.raw is None

    async def test_close_of_a_sandbox_answered_with_an_empty_404_finishes(self) -> None:
        """AgentENV answers a sandbox it no longer has with an empty-body 404, which the SDK fails to parse."""
        provider = E2BProvider(create={"template": "base"}, operations={"retries": 0})
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [_unparsed_404()]
        sandbox.running = False
        FakeApiClient.get_response = FakeHttpResponse(404, "")

        await provider.close(handle)

        assert FakeApiClient.get_calls == [f"/sandboxes/{sandbox.sandbox_id}"]
        assert sandbox.killed is False and handle.raw is None

    @pytest.mark.parametrize("lookup", [FakeHttpResponse(200, {"state": "running"}), ConnectionError("reset")])
    async def test_an_unparsed_kill_reply_for_a_sandbox_not_known_gone_still_fails_the_close(
        self, lookup: object
    ) -> None:
        provider = E2BProvider(create={"template": "base"}, operations={"retries": 0})
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [_unparsed_404()]
        FakeApiClient.get_response = lookup

        with pytest.raises(json.JSONDecodeError):
            await provider.close(handle)

        assert handle.raw is sandbox  # kept, so a later close can retry

    async def test_close_tolerates_already_gone_sandbox(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())

        async def gone(**kwargs):
            raise FakeSandboxNotFound("expired")

        monkeypatch.setattr(handle.raw, "kill", gone)
        await provider.close(handle)
        assert handle.raw is None

    async def test_connectable_provider_serializes_and_connects_mapping(self) -> None:
        provider = E2BProvider()
        assert isinstance(provider, ConnectableProvider)
        descriptor = await provider.serialize_handle(
            SandboxHandle(sandbox_id="sbx-existing", provider_name="e2b", raw=object())
        )
        assert descriptor == {"sandbox_id": "sbx-existing"}

        handle = await provider.connect({**descriptor, "workdir": "/repo"})
        assert handle.sandbox_id == "sbx-existing"
        assert handle.provider_name == "e2b"

    async def test_async_sandbox_serialize_connect_round_trip_preserves_workdir(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        sandbox = await AsyncSandbox(provider, _spec(workdir="/repo")).start()
        descriptor = await sandbox.serialize()
        assert descriptor == {"sandbox_id": "sbx-1", "workdir": "/repo"}

        connected_provider = E2BProvider()
        connected = await AsyncSandbox.connect(descriptor, provider=connected_provider)
        await connected.exec("pwd")
        assert FakeSandbox.instances[-1].exec_calls[-1]["cwd"] == "/repo"

    async def test_aclose_is_a_noop(self) -> None:
        assert await E2BProvider().aclose() is None


# --------------------------------------------------------------------------
# exec
# --------------------------------------------------------------------------


class TestExec:
    async def test_exec_maps_arguments_and_result(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        handle.raw.exec_behaviour = FakeCommandResult(stdout="out", stderr="err", exit_code=0)

        result = await provider.exec(handle, "echo hi", cwd="/app", env={"A": "1"}, timeout_s=42, user="root")
        assert (result.stdout, result.stderr, result.return_code) == ("out", "err", 0)
        call = handle.raw.exec_calls[-1]
        assert call["cmd"] == "echo hi"
        assert call["cwd"] == "/app"
        assert call["envs"]["A"] == "1"
        assert set(call["envs"]) == {"A", "NEMO_GYM_E2B_EXEC"}
        assert call["user"] == "root"
        assert call["timeout"] == 42.0

    async def test_default_exec_timeout_matches_the_public_facade(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        sandbox = await AsyncSandbox(provider, _spec()).start()
        await sandbox.exec("true")
        assert FakeSandbox.instances[0].exec_calls[-1]["timeout"] == 180.0

    async def test_nonzero_exit_is_a_result_not_an_exception(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        handle.raw.exec_behaviour = FakeCommandExit(exit_code=7, stdout="partial", stderr="bad")

        result = await provider.exec(handle, "false")
        assert result.return_code == 7
        assert result.stdout == "partial"
        assert result.stderr == "bad"

    async def test_timeout_is_raised_as_timeout_error(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        handle.raw.exec_behaviour = FakeTimeout("deadline exceeded")

        with pytest.raises(TimeoutError, match=r"deadline exceeded.*wait/stream budget=1s"):
            await provider.exec(handle, "sleep 999", timeout_s=1)

    @pytest.mark.parametrize("background", [False, True])
    async def test_sandbox_not_running_is_a_sandbox_error_result(
        self, monkeypatch: pytest.MonkeyPatch, background: bool
    ) -> None:
        # E2B 2.62+ raises this TimeoutException subclass once the sandbox reached its lifetime.
        not_running = type("FakeSandboxNotRunning", (FakeTimeout,), {})
        sdk = _fake_sdk()
        sdk.SandboxNotRunningException = not_running
        monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", lambda: sdk)
        provider = E2BProvider(create={"template": "base"}, exec={"background": background})
        handle = await provider.create(_spec())
        handle.raw.exec_behaviour = not_running("The sandbox was killed or reached its timeout.")

        result = await provider.exec(handle, "sleep 999", timeout_s=60)

        assert result.error_type == "sandbox"
        assert result.return_code == e2b_provider.SANDBOX_RUNTIME_RETURN_CODE
        assert result.stderr == "e2b sandbox is not running: The sandbox was killed or reached its timeout."

    @pytest.mark.parametrize("timeout_s", [-1, float("nan"), float("inf"), True, "1"])
    async def test_invalid_timeout_is_rejected_before_command_start(self, timeout_s: object) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())

        with pytest.raises(ValueError, match="timeout_s"):
            await provider.exec(handle, "true", timeout_s=timeout_s)

        assert handle.raw.exec_calls == []


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


class TestFiles:
    async def test_upload_then_download_round_trip(self, tmp_path: Path) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())

        source = tmp_path / "in.bin"
        source.write_bytes(b"payload\x00binary")
        await provider.upload_file(handle, source, "/remote/in.bin")

        target = tmp_path / "nested" / "out.bin"
        await provider.download_file(handle, "/remote/in.bin", target)
        assert target.read_bytes() == b"payload\x00binary"

    async def test_upload_missing_file_raises(self, tmp_path: Path) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        with pytest.raises(FileNotFoundError):
            await provider.upload_file(handle, tmp_path / "nope.txt", "/remote/nope.txt")


# --------------------------------------------------------------------------
# Retries
# --------------------------------------------------------------------------


class TestRetries:
    async def test_transient_create_failure_is_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = {"n": 0}

        async def flaky(cls, **kwargs):
            calls["n"] += 1
            raise RuntimeError("502 bad gateway")

        monkeypatch.setattr(FakeSandbox, "create", classmethod(flaky))
        provider = E2BProvider(create={"template": "base"}, operations={"retries": 3, "retry_delay_s": 0})
        with pytest.raises(E2BCreateError, match="502 bad gateway"):
            await provider.create(_spec())
        assert calls["n"] == 1

    async def test_deterministic_errors_are_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = {"n": 0}

        async def not_found(cls, **kwargs):
            calls["n"] += 1
            raise FakeSandboxNotFound("template missing")

        monkeypatch.setattr(FakeSandbox, "create", classmethod(not_found))
        provider = E2BProvider(create={"template": "base"}, operations={"retries": 5, "retry_delay_s": 0})
        with pytest.raises(E2BCreateError):
            await provider.create(_spec())
        assert calls["n"] == 1


# --------------------------------------------------------------------------
# Job attribution
# --------------------------------------------------------------------------

_ATTRIBUTION_ENV_VARS = (
    "NEMO_GYM_TEAM",
    "NEMO_GYM_USER",
    "NEMO_GYM_WORKLOAD",
    "NEMO_GYM_RUN_ID",
    "NEMO_GYM_CONFIG_PATH",
    "SLURM_JOB_ACCOUNT",
    "SLURM_JOB_USER",
    "SLURM_JOB_NAME",
)


class TestAttribution:
    @pytest.fixture(autouse=True)
    def attribution_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in _ATTRIBUTION_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("NEMO_GYM_TEAM", "gym-team")
        monkeypatch.setenv("NEMO_GYM_USER", "alice")
        monkeypatch.setenv("NEMO_GYM_WORKLOAD", "swe-bench")
        monkeypatch.setenv("NEMO_GYM_RUN_ID", "run-123")

    async def test_create_sends_attribution_by_default_and_logs_it_once(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(attribution, "_logged_attribution", False)
        provider = E2BProvider(connection={"api_key": "secret-key"}, create={"template": "base"})
        with caplog.at_level(logging.INFO, logger=attribution.LOGGER.name):
            first = await provider.create(_spec(metadata={"purpose": "test"}))
            second = await provider.create(_spec())

        expected = {
            "nemo-gym.nvidia.com/team": "gym-team",
            "nemo-gym.nvidia.com/user": "alice",
            "nemo-gym.nvidia.com/workload": "swe-bench",
            "nemo-gym.nvidia.com/run": "run-123",
        }
        assert first.raw.create_kwargs["metadata"] == {**expected, "purpose": "test"}
        assert second.raw.create_kwargs["metadata"] == expected
        [record] = [r for r in caplog.records if "Sandbox attribution metadata" in r.getMessage()]
        assert "run-123" in record.getMessage()
        assert "secret-key" not in caplog.text

    async def test_explicit_metadata_wins_over_attribution(self) -> None:
        provider = E2BProvider(create={"template": "base"}, attribution={"team": "cfg-team", "run": "cfg-run"})
        handle = await provider.create(_spec(metadata={"nemo-gym.nvidia.com/team": "explicit-team"}))
        assert handle.raw.create_kwargs["metadata"] == {
            "nemo-gym.nvidia.com/team": "explicit-team",
            "nemo-gym.nvidia.com/user": "alice",
            "nemo-gym.nvidia.com/workload": "swe-bench",
            "nemo-gym.nvidia.com/run": "cfg-run",
        }

    async def test_disabled_attribution_sends_only_spec_metadata(self) -> None:
        provider = E2BProvider(create={"template": "base"}, attribution={"enabled": False, "team": "cfg-team"})
        explicit = await provider.create(_spec(metadata={"purpose": "test"}))
        bare = await provider.create(_spec())
        assert explicit.raw.create_kwargs["metadata"] == {"purpose": "test"}
        assert "metadata" not in bare.raw.create_kwargs

    async def test_key_prefix_names_the_keys(self) -> None:
        provider = E2BProvider(create={"template": "base"}, attribution={"key_prefix": ""})
        handle = await provider.create(_spec())
        assert handle.raw.create_kwargs["metadata"] == {
            "team": "gym-team",
            "user": "alice",
            "workload": "swe-bench",
            "run": "run-123",
        }

    @pytest.mark.parametrize(
        ("config", "message"),
        [({"key_prefix": "Bad Prefix/"}, "key_prefix"), ({"tean": "typo"}, "Unknown AttributionConfig keys")],
    )
    def test_invalid_attribution_config_is_rejected(self, config: dict[str, object], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            E2BProvider(attribution=config)


# --------------------------------------------------------------------------
# Config validation
# --------------------------------------------------------------------------


def test_unknown_config_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown E2BCreateConfig keys"):
        E2BProvider(create={"template": "base", "nope": 1})


@pytest.mark.parametrize(
    "create",
    [
        {"template": ""},
        {"template_map": {"": "template"}},
        {"template_map": {"image": ""}},
        {"template_map": []},
    ],
)
def test_invalid_template_config_is_rejected(create: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError), match=r"create\.template"):
        E2BProvider(create=create)


@pytest.mark.parametrize(
    ("create", "message"),
    [
        ({"network": ["0.0.0.0/0"]}, "create.network must be a mapping"),
        ({"network": {"allow": ["pypi.org"]}}, "Unknown create.network keys: allow"),
        ({"network": {"deny_out": "0.0.0.0/0"}}, "create.network.deny_out must be a list of strings"),
        ({"custom_extension_params": "sandbank"}, "create.custom_extension_params must be a mapping"),
    ],
)
def test_invalid_network_config_is_rejected(create: dict[str, object], message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=re.escape(message)):
        E2BProvider(create=create)


@pytest.mark.parametrize(
    ("section", "config", "message"),
    [
        ("connection", {"request_timeout_s": -1}, "connection.request_timeout_s must be >= 0"),
        ("connection", {"request_timeout_s": float("nan")}, "connection.request_timeout_s must be >= 0"),
        ("create", {"timeout_s": 0}, "create.timeout_s must be > 0"),
        ("create", {"timeout_s": float("inf")}, "create.timeout_s must be > 0"),
        ("create", {"allow_internet_access": "false"}, "create.allow_internet_access must be a boolean or None"),
        ("create", {"idle_policy": "sometimes"}, "create.idle_policy must be one of never, pause, suspend"),
        ("create", {"idle_timeout_s": -1}, "create.idle_timeout_s must be >= 0"),
        ("create", {"idle_timeout_s": None}, "create.idle_timeout_s must be >= 0"),
        ("exec", {"default_timeout_s": -1}, "exec.default_timeout_s must be >= 0"),
        ("exec", {"request_timeout_s": -1}, "exec.request_timeout_s must be >= 0"),
        ("exec", {"reconnect_attempts": -1}, "exec.reconnect_attempts must be >= 0"),
        ("exec", {"reconnect_attempts": 1.5}, "exec.reconnect_attempts must be >= 0"),
        ("operations", {"retries": -1}, "operations.retries must be >= 0"),
        ("operations", {"retries": True}, "operations.retries must be >= 0"),
        ("operations", {"retry_delay_s": -1}, "operations.retry_delay_s must be >= 0"),
        ("operations", {"retry_delay_s": None}, "operations.retry_delay_s must be >= 0"),
        ("operations", {"retry_max_delay_s": -1}, "operations.retry_max_delay_s must be >= 0"),
        ("operations", {"retry_max_delay_s": float("nan")}, "operations.retry_max_delay_s must be >= 0"),
    ],
)
def test_invalid_config_values_are_rejected(section: str, config: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        E2BProvider(**{section: config})


async def test_public_pause_resume_refreshes_e2b_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = E2BProvider(
        connection={"api_key": "test-key", "api_url": "https://gateway.example", "request_timeout_s": 12},
        create={"template": "base"},
    )
    assert isinstance(provider, SupportsSandboxPauseResume)
    async with AsyncSandbox(provider, _spec()) as sandbox:
        await sandbox.start()
        original = FakeSandbox.instances[-1]
        health_check = AsyncMock(side_effect=AssertionError("Status must not wake a paused sandbox"))
        monkeypatch.setattr(original, "is_running", health_check)
        await sandbox.pause()
        assert original.pause_calls == [{"request_timeout": 12}]
        assert await sandbox.status() is SandboxStatus.PAUSED
        health_check.assert_not_called()

        refreshed = FakeSandbox(sandbox_id=original.sandbox_id)
        refreshed.exec_behaviour = FakeCommandResult(stdout="resumed")
        connect = AsyncMock(return_value=refreshed)
        monkeypatch.setattr(FakeSandbox, "connect", connect)
        await sandbox.resume()
        connect.assert_awaited_once_with(
            original.sandbox_id,
            timeout=3600,
            api_key="test-key",
            api_url="https://gateway.example",
            request_timeout=12,
        )
        assert await sandbox.status() is SandboxStatus.RUNNING
        assert (await sandbox.exec("echo resumed")).stdout == "resumed"
        assert original.exec_calls == []
    assert refreshed.killed
    assert not original.killed


def test_sync_public_pause_resume() -> None:
    with Sandbox(E2BProvider(create={"template": "base"}), _spec()) as sandbox:
        sandbox.start()
        sandbox.pause()
        assert sandbox.status() is SandboxStatus.PAUSED
        sandbox.resume()
        assert sandbox.status() is SandboxStatus.RUNNING
        assert sandbox.exec("true").return_code == 0
    assert FakeSandbox.instances[-1].killed


@pytest.mark.parametrize("operation", ["pause", "resume"])
@pytest.mark.parametrize(
    "error", [FakeTimeout("deadline"), ConnectionError("lost"), FakeSandboxNotFound("gone"), asyncio.CancelledError()]
)
async def test_lifecycle_failure_is_not_retried_and_preserves_handle(
    monkeypatch: pytest.MonkeyPatch, operation: str, error: BaseException
) -> None:
    provider = E2BProvider(create={"template": "base"}, operations={"retries": 5, "retry_delay_s": 0})
    handle = await provider.create(_spec())
    original = handle.raw
    call = AsyncMock(side_effect=error)
    if operation == "pause":
        monkeypatch.setattr(original, "pause", call)
    else:
        monkeypatch.setattr(FakeSandbox, "connect", call)
    with pytest.raises(type(error)):
        await getattr(provider, operation)(handle)
    call.assert_awaited_once()
    assert handle.raw is original
    await provider.close(handle)
    assert original.killed


@pytest.mark.parametrize("operation", ["pause", "resume"])
async def test_lifecycle_rejects_closed_handle(operation: str) -> None:
    provider = E2BProvider(create={"template": "base"})
    handle = await provider.create(_spec())
    await provider.close(handle)
    with pytest.raises(RuntimeError, match="carries no e2b sandbox object"):
        await getattr(provider, operation)(handle)
    assert len(FakeSandbox.instances) == 1


async def test_pause_raises_when_the_sandbox_did_not_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = E2BProvider(create={"template": "base"})
    handle = await provider.create(_spec())
    # AgentENV answers 409 during a snapshot or fork, while status reports the sandbox as paused.
    handle.raw.paused = True
    monkeypatch.setattr(handle.raw, "pause", AsyncMock(return_value=False))
    with pytest.raises(RuntimeError, match="refused pause with 409"):
        await provider.pause(handle)


async def test_resume_keeps_the_create_lifetime_and_request_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = E2BProvider(create={"template": "base", "timeout_s": 1800})
    handle = await provider.create(_spec(ttl_s=60, ready_timeout_s=90))
    connect = AsyncMock(return_value=FakeSandbox(sandbox_id=handle.sandbox_id))
    monkeypatch.setattr(FakeSandbox, "connect", connect)
    await provider.resume(handle)
    # The provider lifetime applies: the handle does not keep the spec's ttl_s.
    connect.assert_awaited_once_with(handle.sandbox_id, timeout=1800, request_timeout=90.0)


async def test_resume_prefers_the_configured_request_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = E2BProvider(connection={"request_timeout_s": 12}, create={"template": "base"})
    handle = await provider.create(_spec(ready_timeout_s=90))
    connect = AsyncMock(return_value=FakeSandbox(sandbox_id=handle.sandbox_id))
    monkeypatch.setattr(FakeSandbox, "connect", connect)
    await provider.resume(handle)
    # connection.request_timeout_s wins over the ready_timeout_s the create handle kept.
    connect.assert_awaited_once_with(handle.sandbox_id, timeout=3600, request_timeout=12)


@pytest.mark.parametrize(("timeout_s", "sent"), [(90.4, 91), (0.2, 1)])
async def test_resume_sends_whole_second_lifetime(
    monkeypatch: pytest.MonkeyPatch, timeout_s: float, sent: int
) -> None:
    provider = E2BProvider(create={"template": "base", "timeout_s": timeout_s})
    handle = await provider.create(_spec())
    connect = AsyncMock(return_value=FakeSandbox(sandbox_id=handle.sandbox_id))
    monkeypatch.setattr(FakeSandbox, "connect", connect)
    await provider.resume(handle)
    assert connect.await_args.kwargs["timeout"] == sent
    assert type(connect.await_args.kwargs["timeout"]) is int


async def test_create_kills_at_timeout_by_default() -> None:
    # E2B 2.42+ omits lifecycle fields unless asked, and AgentENV then pauses timed-out
    # sandboxes forever; the default must request deletion explicitly.
    provider = E2BProvider(create={"template": "base"})
    handle = await provider.create(_spec(ttl_s=60))
    assert handle.raw.create_kwargs["lifecycle"] == {"on_timeout": "kill", "auto_resume": False}


@pytest.mark.parametrize("auto_resume", [None, True, False])
async def test_create_lifecycle_policy(auto_resume: bool | None) -> None:
    provider = E2BProvider(create={"template": "base", "auto_resume": auto_resume})
    handle = await provider.create(_spec(ttl_s=12.5))
    assert handle.raw.create_kwargs["timeout"] == 13
    if auto_resume is None:
        assert "lifecycle" not in handle.raw.create_kwargs
    else:
        assert handle.raw.create_kwargs["lifecycle"] == {
            "on_timeout": "pause" if auto_resume else "kill",
            "auto_resume": auto_resume,
        }


@pytest.mark.parametrize("invalid", [0, 1, "false", "true", [], {}])
def test_create_auto_resume_rejects_non_boolean(invalid: object) -> None:
    with pytest.raises(ValueError, match="create.auto_resume must be a boolean or None"):
        E2BProvider(create={"auto_resume": invalid})


@pytest.mark.parametrize("auto_resume", [True, False])
@pytest.mark.parametrize("custom_extension_params", [None, {"sandbank": "all"}])
async def test_real_sdk_serializes_lifecycle_policy(
    monkeypatch: pytest.MonkeyPatch, auto_resume: bool, custom_extension_params: dict | None
) -> None:
    pytest.importorskip("e2b")
    import json

    import httpx

    from nemo_gym.sandbox.providers._http_transport import GymAiohttpTransport

    bodies = []

    async def capture_request(self, request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        raise ConnectionError("captured before network")

    # Install the Gym transport here, so this test never depends on test order to stay off the network.
    monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "{}")
    monkeypatch.setattr(e2b_sdk, "_CONFIGURED_SDK_MODULES", {})
    monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", _REAL_PROVIDER_REQUIRE_E2B_SDK)
    monkeypatch.setattr(GymAiohttpTransport, "handle_async_request", capture_request)
    provider = E2BProvider(
        connection={"api_key": "test-key", "validate_api_key": False},
        create={"template": "base", "auto_resume": auto_resume, "custom_extension_params": custom_extension_params},
    )
    # The SDK create and the REST create (custom_extension_params) send the same lifecycle.
    with pytest.raises(E2BCreateError, match="captured before network"):
        await provider.create(_spec(ttl_s=7))
    assert len(bodies) == 1
    assert bodies[0]["autoPause"] is auto_resume
    assert bodies[0]["autoResume"] == {"enabled": auto_resume}
    assert bodies[0]["timeout"] == 7


@pytest.mark.parametrize(
    ("state", "expected"),
    [("running", SandboxStatus.RUNNING), ("paused", SandboxStatus.PAUSED), ("resuming", SandboxStatus.UNKNOWN)],
)
async def test_status_reads_control_plane_without_waking_sandbox(
    monkeypatch: pytest.MonkeyPatch, state: str, expected: SandboxStatus
) -> None:
    provider = E2BProvider(connection={"request_timeout_s": 12}, create={"template": "base"})
    handle = await provider.create(_spec())

    async def get_info(**kwargs):
        assert kwargs == {"request_timeout": 12}
        return types.SimpleNamespace(state=state)

    async def forbidden_health_check(**kwargs):
        pytest.fail("Status must not send traffic that resumes a paused sandbox")

    monkeypatch.setattr(handle.raw, "get_info", get_info)
    monkeypatch.setattr(handle.raw, "is_running", forbidden_health_check)
    assert await provider.status(handle) is expected


async def test_status_control_plane_failure_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = E2BProvider(create={"template": "base"})
    handle = await provider.create(_spec())

    async def unavailable(**kwargs):
        raise ConnectionError("control plane unavailable")

    monkeypatch.setattr(handle.raw, "get_info", unavailable)
    assert await provider.status(handle) is SandboxStatus.UNKNOWN


@pytest.mark.parametrize(
    ("state", "expected"),
    [("running", SandboxStatus.RUNNING), ("paused", SandboxStatus.PAUSED), ("gone", SandboxStatus.STOPPED)],
)
async def test_real_sdk_status_only_reads_control_plane(
    monkeypatch: pytest.MonkeyPatch, state: str, expected: SandboxStatus
) -> None:
    pytest.importorskip("e2b")
    import json

    import httpx

    from nemo_gym.sandbox.providers._http_transport import GymAiohttpTransport

    sandbox = {"templateID": "base", "sandboxID": "sbx-1", "clientID": "client", "envdVersion": "0.2.0"}
    requests: list[tuple[str, str]] = []

    hook_uploads: list[dict[str, str]] = []

    async def fake_api(self, request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path.endswith("/sandboxes"):
            return httpx.Response(201, json=sandbox, request=request)
        if request.method == "POST" and request.url.path.endswith("/files"):
            # The create's login-shell hook, uploaded to envd.
            hook_uploads.append(dict(request.url.params))
            entry = {"name": "zz-nemo-gym-env.sh", "type": "file", "path": request.url.params["path"]}
            return httpx.Response(200, json=[entry], request=request)
        if request.method == "GET" and request.url.path.endswith("/sandboxes/sbx-1"):
            if state == "gone":
                # Killed at its timeout: the SDK's 404 must read as STOPPED, not UNKNOWN.
                return httpx.Response(404, json={"code": 404, "message": "sandbox not found"}, request=request)
            detail = {
                **sandbox,
                "startedAt": "2026-01-01T00:00:00Z",
                "endAt": "2026-01-01T01:00:00Z",
                "cpuCount": 2,
                "memoryMB": 1024,
                "diskSizeMB": 1024,
                "state": state,
            }
            return httpx.Response(200, content=json.dumps(detail), request=request)
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    # Install the Gym transport here, so this test never depends on test order to stay off the network.
    monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "{}")
    monkeypatch.setattr(e2b_sdk, "_CONFIGURED_SDK_MODULES", {})
    monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", _REAL_PROVIDER_REQUIRE_E2B_SDK)
    monkeypatch.setattr(GymAiohttpTransport, "handle_async_request", fake_api)
    provider = E2BProvider(
        connection={"api_key": "test-key", "validate_api_key": False},
        create={"template": "base", "restore_login_env": True},
    )
    handle = await provider.create(_spec())
    assert hook_uploads == [{"path": _LOGIN_ENV_HOOK_PATH, "username": "root"}]
    requests.clear()

    assert await provider.status(handle) is expected
    # Only the control-plane GET: an envd health check would resume a paused sandbox.
    assert [method for method, _ in requests] == ["GET"]
    assert requests[0][1].endswith("/sandboxes/sbx-1")


# --------------------------------------------------------------------------
# Snapshots -- AgentENV saves the whole VM, processes included
# --------------------------------------------------------------------------


class TestSnapshots:
    def test_the_provider_snapshots_and_keeps_processes(self) -> None:
        provider = E2BProvider()
        assert isinstance(provider, SupportsSandboxSnapshot)
        assert provider_capabilities(provider).snapshot_keeps == {"files", "processes"}

    def test_a_provider_that_declares_no_capabilities_keeps_nothing_in_a_snapshot(self) -> None:
        assert provider_capabilities(object()) == SandboxCapabilities()
        # Only a SandboxCapabilities counts: a look-alike attribute is not read as one.
        assert provider_capabilities(types.SimpleNamespace(capabilities={"snapshot_keeps": {"processes"}})) == (
            SandboxCapabilities()
        )

    async def test_snapshot_returns_the_id_and_sends_no_name_by_default(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())

        snapshot_id = await provider.snapshot(handle, name="ng-run-ckpt-key-1")

        assert snapshot_id == "tmpl1:default"
        assert handle.raw.snapshot_names == [None], "a name would become a team-wide template alias"
        await provider.wait_snapshot_ready(snapshot_id)  # usable at once: nothing to wait for

    async def test_snapshot_sends_the_name_when_configured(self) -> None:
        provider = E2BProvider(create={"template": "base"}, snapshots={"send_names": True})
        handle = await provider.create(_spec())

        await provider.snapshot(handle, name="ng-run-ckpt-key-1")

        assert handle.raw.snapshot_names == ["ng-run-ckpt-key-1"]

    async def test_a_named_snapshot_whose_request_fails_is_deleted_by_its_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def failing(self, name=None, **kwargs):
            raise FakeSdkError("500: reply lost", status_code=500)

        monkeypatch.setattr(FakeSandbox, "create_snapshot", failing)
        provider = E2BProvider(create={"template": "base"}, snapshots={"send_names": True})
        handle = await provider.create(_spec())

        with pytest.raises(FakeSdkError, match="reply lost"):
            await provider.snapshot(handle, name="ng-run-ckpt-key-1")
        # The service may have taken it all the same, and nobody has its id: the name is all that finds it.
        await provider.aclose()
        assert FakeSandbox.delete_snapshot_calls == ["ng-run-ckpt-key-1"]

    async def test_a_named_snapshot_cancelled_through_a_cancel_scope_is_deleted_by_its_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        requested = asyncio.Event()

        async def hanging(self, name=None, **kwargs):
            requested.set()
            await asyncio.Event().wait()

        original_delete = FakeSandbox.delete_snapshot.__func__

        async def suspending_delete(cls, snapshot_id, **kwargs):
            await asyncio.sleep(0.05)
            return await original_delete(cls, snapshot_id, **kwargs)

        monkeypatch.setattr(FakeSandbox, "create_snapshot", hanging)
        monkeypatch.setattr(FakeSandbox, "delete_snapshot", classmethod(suspending_delete))
        provider = E2BProvider(create={"template": "base"}, snapshots={"send_names": True})
        handle = await provider.create(_spec())

        async with anyio.create_task_group() as group:
            group.start_soon(lambda: provider.snapshot(handle, name="ng-run-ckpt-key-1"))
            async with asyncio.timeout(10):
                await requested.wait()
            group.cancel_scope.cancel()
        # A delete awaited in the cancelled request would have ended at its first suspension.
        async with asyncio.timeout(10):
            await provider.aclose()
        assert FakeSandbox.delete_snapshot_calls == ["ng-run-ckpt-key-1"]

    async def test_a_snapshot_without_a_sent_name_is_not_deleted_when_its_request_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def failing(self, name=None, **kwargs):
            raise FakeSdkError("500: reply lost", status_code=500)

        monkeypatch.setattr(FakeSandbox, "create_snapshot", failing)
        provider = E2BProvider(create={"template": "base"})
        with pytest.raises(FakeSdkError):
            await provider.snapshot(await provider.create(_spec()), name="ng-run-ckpt-key-1")
        await provider.aclose()
        assert FakeSandbox.delete_snapshot_calls == []

    async def test_a_snapshot_that_returns_its_id_is_not_deleted(self) -> None:
        provider = E2BProvider(create={"template": "base"}, snapshots={"send_names": True})
        await provider.snapshot(await provider.create(_spec()), name="ng-run-ckpt-key-1")
        await provider.aclose()
        assert FakeSandbox.delete_snapshot_calls == [] and len(FakeSandbox.snapshots) == 1

    async def test_a_named_snapshot_survives_a_refused_request_for_the_same_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # AgentENV refuses a name a snapshot already holds, and a delete by name deletes the snapshot that holds it.
        original_create = FakeSandbox.create_snapshot
        original_delete = FakeSandbox.delete_snapshot.__func__

        async def create_refusing_a_taken_name(self, name=None, **kwargs):
            if any(f"team-slug/{name}:default" in entry["names"] for entry in FakeSandbox.snapshots.values()):
                raise FakeSdkError(f"400: AliasConflict: alias {name!r} is already in use", status_code=400)
            return await original_create(self, name, **kwargs)

        async def delete_by_id_or_name(cls, snapshot_id, **kwargs):
            held = [
                key for key, entry in cls.snapshots.items() if f"team-slug/{snapshot_id}:default" in entry["names"]
            ]
            return await original_delete(cls, held[0] if held else snapshot_id, **kwargs)

        monkeypatch.setattr(FakeSandbox, "create_snapshot", create_refusing_a_taken_name)
        monkeypatch.setattr(FakeSandbox, "delete_snapshot", classmethod(delete_by_id_or_name))
        provider = E2BProvider(create={"template": "base"}, snapshots={"send_names": True})
        handle = await provider.create(_spec())
        snapshot_id = await provider.snapshot(handle, name="checkpoint-1")

        with pytest.raises(FakeSdkError, match="AliasConflict"):
            await provider.snapshot(handle, name="checkpoint-1")
        await provider.aclose()

        assert FakeSandbox.delete_snapshot_calls == []
        assert list(FakeSandbox.snapshots) == [snapshot_id]

    @pytest.mark.parametrize(
        ("error", "refused"),
        [
            (FakeSdkError("400: AliasConflict", status_code=400), True),
            (FakeSdkError("409: conflict", status_code=409), True),
            (Exception("404: b'sandbox not found'"), True),
            (FakeSdkError("408: request timeout", status_code=408), False),
            (FakeSdkError("500: reply lost", status_code=500), False),
            (FakeTimeout("Request timed out"), False),
            (json.JSONDecodeError("Expecting value", "", 0), False),
            (ConnectionError("connection reset"), False),
        ],
    )
    def test_only_a_client_error_counts_as_a_refused_request(self, error: Exception, refused: bool) -> None:
        assert e2b_provider._is_refused(error) is refused

    @pytest.mark.parametrize("gone", [True, False])
    async def test_a_snapshot_answered_with_an_empty_404_names_the_sandbox_gone(
        self, monkeypatch: pytest.MonkeyPatch, gone: bool
    ) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())

        async def unparsed_reply(name=None, **kwargs):
            raise _unparsed_404()

        monkeypatch.setattr(handle.raw, "create_snapshot", unparsed_reply)
        FakeApiClient.get_response = FakeHttpResponse(404 if gone else 200, "")

        if gone:
            with pytest.raises(E2BSnapshotError, match="sbx-1' is gone"):
                await provider.snapshot(handle)
        else:
            with pytest.raises(json.JSONDecodeError):
                await provider.snapshot(handle)

    async def test_snapshot_needs_an_sdk_that_can_create_snapshots(self) -> None:
        provider = E2BProvider()
        handle = SandboxHandle(sandbox_id="sbx-old", provider_name="e2b", raw=types.SimpleNamespace())
        with pytest.raises(E2BSnapshotError, match="create_snapshot"):
            await provider.snapshot(handle)

    async def test_create_from_snapshot_starts_from_the_snapshot_template(self) -> None:
        provider = E2BProvider(create={"template": "base", "auto_resume": False}, attribution={"enabled": False})

        handle = await provider.create_from_snapshot("tmpl7:default", _spec(ttl_s=300, metadata={"run": "1"}))

        kwargs = handle.raw.create_kwargs
        assert kwargs["template"] == "tmpl7:default"
        assert kwargs["timeout"] == 300 and kwargs["metadata"] == {"run": "1"}
        assert kwargs["lifecycle"] == {"on_timeout": "kill", "auto_resume": False}

    async def test_create_from_snapshot_keeps_the_guest_clock_when_configured(self) -> None:
        provider = E2BProvider(
            create={"template": "base", "custom_extension_params": {"sandbank": "all"}},
            snapshots={"keep_guest_clock": True},
        )

        handle = await provider.create_from_snapshot("tmpl7:default", _spec(ttl_s=300))

        [call] = FakeApiClient.calls
        assert call["json"]["templateID"] == "tmpl7:default"
        # A create's parameters replace the snapshot's, so the configured ones go along.
        assert call["json"]["customExtensionParams"] == {"sandbank": "all", "keepGuestClock": True}
        assert handle.sandbox_id == "sbx-rest"

    async def test_keeping_the_guest_clock_needs_no_other_extension_params(self) -> None:
        provider = E2BProvider(create={"template": "base"}, snapshots={"keep_guest_clock": True})

        await provider.create_from_snapshot("tmpl7:default", _spec())

        [call] = FakeApiClient.calls
        assert call["json"]["customExtensionParams"] == {"keepGuestClock": True}

    async def test_a_template_never_starts_with_the_guest_clock_kept(self) -> None:
        # A template started with keepGuestClock would run on its build-time clock.
        plain = E2BProvider(create={"template": "base"}, snapshots={"keep_guest_clock": True})
        await plain.create(_spec())
        assert FakeApiClient.calls == []

        with_params = E2BProvider(
            create={"template": "base", "custom_extension_params": {"sandbank": "all"}},
            snapshots={"keep_guest_clock": True},
        )
        await with_params.create(_spec())
        [call] = FakeApiClient.calls
        assert call["json"]["customExtensionParams"] == {"sandbank": "all"}

    async def test_create_from_snapshot_sends_no_clock_parameter_by_default(self) -> None:
        provider = E2BProvider(create={"template": "base"})

        handle = await provider.create_from_snapshot("tmpl7:default", _spec())

        assert FakeApiClient.calls == [], "created through the SDK"
        assert handle.raw.create_kwargs["template"] == "tmpl7:default"

    @pytest.mark.parametrize(
        ("status", "body"), [(404, "template tmpl9 not found"), (400, "template 'tmpl9' not found")]
    )
    async def test_a_missing_snapshot_is_named_when_the_guest_clock_is_kept(
        self, monkeypatch: pytest.MonkeyPatch, status: int, body: str
    ) -> None:
        monkeypatch.setattr(FakeApiClient, "response", FakeHttpResponse(status, body))
        provider = E2BProvider(create={"template": "base"}, snapshots={"keep_guest_clock": True})

        with pytest.raises(SandboxSnapshotNotFoundError, match="tmpl9:default"):
            await provider.create_from_snapshot("tmpl9:default", _spec())

    async def test_another_refusal_is_not_a_missing_snapshot_when_the_guest_clock_is_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(FakeApiClient, "response", FakeHttpResponse(400, "invalid metadata"))
        provider = E2BProvider(create={"template": "base"}, snapshots={"keep_guest_clock": True})

        with pytest.raises(E2BCreateError, match="invalid metadata") as raised:
            await provider.create_from_snapshot("tmpl7:default", _spec())
        assert not isinstance(raised.value, SandboxSnapshotNotFoundError)

    def test_keep_guest_clock_must_be_a_boolean(self) -> None:
        with pytest.raises(ValueError, match="snapshots.keep_guest_clock must be a boolean"):
            E2BProvider(snapshots={"keep_guest_clock": "yes"})

    @pytest.mark.parametrize(
        "snapshot_id", ["missing-typed:default", "missing-plain-text:default", "missing-bad-request:default"]
    )
    async def test_create_from_a_missing_snapshot_raises_snapshot_not_found(self, snapshot_id: str) -> None:
        provider = E2BProvider()
        with pytest.raises(SandboxSnapshotNotFoundError, match=snapshot_id) as raised:
            await provider.create_from_snapshot(snapshot_id, _spec())
        assert raised.value.snapshot_id == snapshot_id

    def test_snapshot_errors_are_sandbox_snapshot_errors(self) -> None:
        assert issubclass(E2BSnapshotError, SandboxSnapshotError)

    async def test_another_bad_request_from_a_snapshot_is_not_a_missing_snapshot(self) -> None:
        provider = E2BProvider()
        with pytest.raises(E2BCreateError, match="invalid metadata") as raised:
            await provider.create_from_snapshot("invalid:default", _spec())
        assert not isinstance(raised.value, SandboxSnapshotNotFoundError)

    async def test_restoring_through_the_sandbox_facade_forks_the_snapshot(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        source = await provider.create(_spec())
        snapshot_id = await provider.snapshot(source)

        sandbox = await AsyncSandbox(provider, _spec(), owns_provider=False).start(snapshot_id=snapshot_id)

        assert FakeSandbox.instances[-1].create_kwargs["template"] == snapshot_id
        assert sandbox.sandbox_id == FakeSandbox.instances[-1].sandbox_id

    async def test_delete_snapshot_deletes_and_tolerates_a_snapshot_already_gone(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        snapshot_id = await provider.snapshot(await provider.create(_spec()))

        await provider.delete_snapshot(snapshot_id)
        await provider.delete_snapshot(snapshot_id)  # the SDK answers False for a 404
        FakeSandbox.delete_snapshot_outcomes.append(FakeSdkError("404: b'not found'", status_code=404))
        await provider.delete_snapshot(snapshot_id)  # AgentENV's plain-text 404

        assert FakeSandbox.snapshots == {}
        assert FakeSandbox.delete_snapshot_calls == [snapshot_id] * 3

    @pytest.mark.parametrize("gone", [True, False])
    async def test_a_delete_answered_with_an_empty_404_counts_as_deleted_only_for_a_snapshot_gone(
        self, gone: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = E2BProvider(operations={"retries": 0})
        FakeSandbox.delete_snapshot_outcomes.append(_unparsed_404())
        monkeypatch.setattr(
            FakeApiClient, "get_response", FakeHttpResponse(404 if gone else 200, {"templateID": "tmpl1"})
        )
        if gone:
            await provider.delete_snapshot("tmpl1:default")
        else:
            with pytest.raises(SandboxSnapshotError):
                await provider.delete_snapshot("tmpl1:default")
        assert FakeApiClient.get_calls == ["/templates/tmpl1"]

    async def test_delete_snapshot_retries_a_transient_failure_and_raises_a_persistent_one(self) -> None:
        provider = E2BProvider(operations={"retries": 1, "retry_delay_s": 0.0})
        FakeSandbox.delete_snapshot_outcomes.extend([ConnectionError("reset"), False])
        await provider.delete_snapshot("tmpl1:default")

        FakeSandbox.delete_snapshot_outcomes.extend([FakeSdkError("500: boom", 500), FakeSdkError("500: boom", 500)])
        with pytest.raises(SandboxSnapshotError, match="500") as raised:
            await provider.delete_snapshot("tmpl1:default")
        assert raised.value.snapshot_id == "tmpl1:default"

    async def test_list_snapshots_returns_snapshot_infos_filtered_by_name_without_namespace_or_tag(self) -> None:
        provider = E2BProvider(create={"template": "base"}, snapshots={"send_names": True, "list_by_name": True})
        handle = await provider.create(_spec())
        kept = await provider.snapshot(handle, name="ng-run1-a")
        await provider.snapshot(handle, name="other-run")
        FakeSandbox.snapshots["tmpl-unnamed:default"] = {"names": [], "sandbox_id": "x"}

        # The checkpointer's sweep reads .name and .snapshot_id of each entry.
        assert await provider.list_snapshots("ng-run1-") == [SandboxSnapshotInfo(snapshot_id=kept, name="ng-run1-a")]
        listed = {info.snapshot_id: info.name for info in await provider.list_snapshots("")}
        assert set(listed) == set(FakeSandbox.snapshots)
        assert listed["tmpl-unnamed:default"] is None

    @pytest.mark.parametrize("send_names", [False, True])
    async def test_without_listing_by_name_a_prefix_finds_none_and_the_service_is_not_asked(
        self, send_names: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Also with names on: a checkpoint release waits for this listing, and it may never answer.
        monkeypatch.setattr(FakeSandbox, "list_snapshots", classmethod(lambda cls, **kwargs: pytest.fail("listed")))
        assert await E2BProvider(snapshots={"send_names": send_names}).list_snapshots("ng-run1-") == []

    async def test_a_listing_that_does_not_answer_ends_at_its_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Hanging(FakeSnapshotPaginator):
            async def next_items(self):
                await asyncio.Event().wait()

        monkeypatch.setattr(FakeSandbox, "list_snapshots", classmethod(lambda cls, **kwargs: Hanging([[]])))
        provider = E2BProvider(snapshots={"list_by_name": True}, operations={"snapshot_list_timeout_s": 0.05})
        async with asyncio.timeout(10):
            with pytest.raises(SandboxSnapshotError, match="did not finish within 0.05s"):
                await provider.list_snapshots("ng-")

    @pytest.mark.parametrize("invalid", [0, -1, None, "300"])
    def test_the_listing_budget_must_be_positive(self, invalid: object) -> None:
        with pytest.raises(ValueError, match="snapshot_list_timeout_s"):
            E2BProvider(operations={"snapshot_list_timeout_s": invalid})

    def test_list_by_name_must_be_a_boolean(self) -> None:
        with pytest.raises(ValueError, match="list_by_name must be a boolean"):
            E2BProvider(snapshots={"list_by_name": "yes"})

    async def test_a_failed_listing_raises_a_snapshot_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Failing(FakeSnapshotPaginator):
            async def next_items(self):
                raise FakeSdkError("500: boom", 500)

        monkeypatch.setattr(FakeSandbox, "list_snapshots", classmethod(lambda cls, **kwargs: Failing([[]])))
        with pytest.raises(SandboxSnapshotError, match="500"):
            await E2BProvider(snapshots={"list_by_name": True}).list_snapshots("ng-")


# --------------------------------------------------------------------------
# Lease -- a sandbox whose creator died ends one lease later
# --------------------------------------------------------------------------


class TestLease:
    async def test_without_a_lease_the_sandbox_gets_its_full_lifetime_and_no_renewal(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec(ttl_s=600))
        assert handle.raw.create_kwargs["timeout"] == 600
        await provider._renew_leases()
        assert handle.raw.set_timeout_calls == []

    async def test_a_leased_sandbox_is_created_with_the_lease_and_renewed_to_it(self) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        handle = await provider.create(_spec(ttl_s=600))
        try:
            assert handle.raw.create_kwargs["timeout"] == 60
            await provider._renew_leases()
            assert handle.raw.set_timeout_calls == [60]
        finally:
            await provider.aclose()

    async def test_renewal_never_extends_past_the_sandbox_lifetime(self, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = [1000.0]
        monkeypatch.setattr(e2b_provider, "monotonic", lambda: clock[0])
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        handle = await provider.create(_spec(ttl_s=100))
        try:
            clock[0] += 70  # 30 s of lifetime left
            await provider._renew_leases()
            clock[0] += 40  # lifetime over: no renewal, the lease is dropped
            await provider._renew_leases()
            assert handle.raw.set_timeout_calls == [30]
            assert provider._leases == {}
        finally:
            await provider.aclose()

    async def test_a_sandbox_gone_or_closed_is_no_longer_renewed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ids = iter(["sbx-gone", "sbx-closed", "sbx-kept"])

        async def create(**kwargs):
            return FakeSandbox(sandbox_id=next(ids), **kwargs)

        monkeypatch.setattr(FakeSandbox, "create", create)
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        gone = await provider.create(_spec())
        closed = await provider.create(_spec())
        kept = await provider.create(_spec())
        gone_sandbox, closed_sandbox = gone.raw, closed.raw
        try:
            # Not found two rounds in a row: one miss could be a gateway replica that has not seen the sandbox.
            gone_sandbox.set_timeout_outcomes.extend([FakeSandboxNotFound("gone"), FakeSandboxNotFound("gone")])
            kept.raw.set_timeout_outcomes.append(ConnectionError("blip"))  # retried next round
            await provider.close(closed)
            for _ in range(3):
                await provider._renew_leases()
            assert gone_sandbox.set_timeout_calls == [60, 60]
            assert closed_sandbox.set_timeout_calls == []
            assert kept.raw.set_timeout_calls == [60, 60, 60]
        finally:
            await provider.aclose()

    @pytest.mark.parametrize("gone", [True, False])
    async def test_a_renewal_answered_with_an_empty_404_stops_only_for_a_sandbox_gone(self, gone: bool) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        handle = await provider.create(_spec())
        try:
            handle.raw.set_timeout_outcomes.extend([_unparsed_404(), _unparsed_404()])
            FakeApiClient.get_response = FakeHttpResponse(404 if gone else 200, "")
            for _ in range(3):
                await provider._renew_leases()
            assert handle.raw.set_timeout_calls == ([60, 60] if gone else [60, 60, 60])
        finally:
            await provider.aclose()

    async def test_one_renewal_not_found_keeps_the_lease(self) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        handle = await provider.create(_spec())
        try:
            handle.raw.set_timeout_outcomes.extend(
                [FakeSandboxNotFound("replica"), None, FakeSandboxNotFound("replica")]
            )
            for _ in range(4):
                await provider._renew_leases()
            assert handle.raw.set_timeout_calls == [60] * 4  # the count starts over after a renewal that succeeded
            assert handle.sandbox_id in provider._leases
        finally:
            await provider.aclose()

    async def test_aclose_stops_the_renewal_loop(self) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        await provider.create(_spec())
        task = provider._lease_task
        assert task is not None and not task.done()
        await provider.aclose()
        assert task.done() and provider._leases == {}

    async def test_the_renewal_loop_renews_every_third_of_a_lease(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_sleep = asyncio.sleep
        slept: list[float] = []

        async def recording_sleep(delay: float) -> None:
            slept.append(delay)
            await real_sleep(0)

        monkeypatch.setattr(e2b_provider.asyncio, "sleep", recording_sleep)
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        handle = await provider.create(_spec())
        try:
            async with asyncio.timeout(10):
                while len(handle.raw.set_timeout_calls) < 2:
                    await real_sleep(0)
            # Each round waits a third of the lease, not the lease.
            assert set(slept) == {20.0}
        finally:
            await provider.aclose()

    def test_lease_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="renew_ttl_s"):
            E2BProvider(create={"renew_ttl_s": 0})

    def test_a_lease_needs_a_lifetime(self) -> None:
        # Renewed for ever otherwise: nothing but close() would end the sandbox.
        with pytest.raises(ValueError, match="renew_ttl_s needs create.timeout_s"):
            E2BProvider(create={"renew_ttl_s": 60.0, "timeout_s": None})

    async def test_a_renewal_that_hangs_is_cut_off_and_the_round_finishes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(e2b_provider, "LEASE_RENEW_TIMEOUT_S", 0.05)
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        hung, healthy = FakeSandbox("sbx-hung"), FakeSandbox("sbx-healthy")

        async def never(timeout, **kwargs):
            await asyncio.Event().wait()

        hung.set_timeout = never
        provider._leases = {
            sandbox.sandbox_id: e2b_provider._Lease(sandbox=sandbox, lifetime_end=None) for sandbox in (hung, healthy)
        }

        async with asyncio.timeout(10):
            await provider._renew_leases()

        assert healthy.set_timeout_calls == [60]
        assert "sbx-hung" in provider._leases, "a renewal cut off is tried again next round"
        provider._leases.clear()

    async def test_the_lookup_after_an_unparsed_reply_counts_against_the_renewal_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(e2b_provider, "LEASE_RENEW_TIMEOUT_S", 0.05)

        async def hanging_get(self, url):
            await asyncio.Event().wait()

        monkeypatch.setattr(FakeApiClient, "get", hanging_get)
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        try:
            handle = await provider.create(_spec())
            handle.raw.set_timeout_outcomes.append(_unparsed_404())
            async with asyncio.timeout(10):
                await provider._renew_leases()
            assert handle.sandbox_id in provider._leases
        finally:
            await provider.aclose()

    async def test_a_slow_renewal_does_not_hold_up_the_ones_waiting_for_a_slot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(e2b_provider, "LEASE_RENEW_CONCURRENCY", 2)
        release = asyncio.Event()
        running = 0
        most = 0
        renewed: list[str] = []

        class Renewable:
            def __init__(self, sandbox_id: str) -> None:
                self.sandbox_id = sandbox_id

            async def set_timeout(self, timeout, **kwargs):
                nonlocal running, most
                running += 1
                most = max(most, running)
                try:
                    if self.sandbox_id == "slow":
                        await release.wait()
                    else:
                        await asyncio.sleep(0)
                    renewed.append(self.sandbox_id)
                finally:
                    running -= 1

        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        ids = ["slow", "a", "b", "c", "d"]
        provider._leases = {name: e2b_provider._Lease(sandbox=Renewable(name), lifetime_end=None) for name in ids}
        round_ = asyncio.create_task(provider._renew_leases())
        async with asyncio.timeout(10):
            while len(renewed) < 4:
                await asyncio.sleep(0)
        # Everything else went through the free slot while the slow one kept its own.
        assert sorted(renewed) == ["a", "b", "c", "d"] and not round_.done()
        release.set()
        async with asyncio.timeout(10):
            await round_
        assert most == 2
        provider._leases.clear()

    async def test_resuming_a_leased_sandbox_grants_one_lease_and_renews_the_resumed_handle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0, "timeout_s": 3600})
        try:
            handle = await provider.create(_spec())
            created = handle.raw
            resumed = FakeSandbox(sandbox_id=handle.sandbox_id)
            connect = AsyncMock(return_value=resumed)
            monkeypatch.setattr(FakeSandbox, "connect", connect)

            await provider.resume(handle)

            # One lease, not the full lifetime: a process that dies after the resume leaves it for a lease.
            assert connect.await_args.kwargs["timeout"] == 60
            await provider._renew_leases()
            assert resumed.set_timeout_calls == [60] and created.set_timeout_calls == []
        finally:
            await provider.aclose()

    async def test_resuming_near_the_end_of_the_lifetime_grants_only_what_is_left(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0, "timeout_s": 3600})
        try:
            handle = await provider.create(_spec())
            provider._leases[handle.sandbox_id].lifetime_end = e2b_provider.monotonic() + 20
            connect = AsyncMock(return_value=FakeSandbox(sandbox_id=handle.sandbox_id))
            monkeypatch.setattr(FakeSandbox, "connect", connect)
            await provider.resume(handle)
            assert 1 <= connect.await_args.kwargs["timeout"] <= 20
        finally:
            await provider.aclose()

    async def test_a_resume_that_fails_keeps_the_handle_and_the_lease(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        try:
            handle = await provider.create(_spec())
            created = handle.raw
            monkeypatch.setattr(FakeSandbox, "connect", AsyncMock(side_effect=FakeSdkError("500: boom", 500)))
            with pytest.raises(FakeSdkError):
                await provider.resume(handle)
            assert handle.raw is created and provider._leases[handle.sandbox_id].sandbox is created
        finally:
            await provider.aclose()


# --------------------------------------------------------------------------
# Provider options the SWE servers and OpenSandbox-shaped configs carry
# --------------------------------------------------------------------------


class TestProviderOptions:
    async def test_resource_requests_are_reported_once_and_not_sent(self, caplog: pytest.LogCaptureFixture) -> None:
        provider = E2BProvider(create={"template": "base"})
        options = {"resource_requests": {"cpu": 2}}
        with caplog.at_level("WARNING"):
            first = await provider.create(_spec(provider_options=options))
            await provider.create(_spec(provider_options=options))
        assert sum("resource_requests" in record.getMessage() for record in caplog.records) == 1
        assert "resource_requests" not in first.raw.create_kwargs

    async def test_a_deny_rule_under_default_deny_is_refused_on_a_fork_through_the_rest_create(self) -> None:
        provider = E2BProvider(create={"template": "base"}, snapshots={"keep_guest_clock": True})
        policy = {
            "defaultAction": "deny",
            "egress": [{"action": "deny", "target": "10.1.0.0/16"}, {"action": "allow", "target": "10.0.0.0/8"}],
        }
        with pytest.raises(ValueError, match="deny rules under defaultAction deny"):
            await provider.create_from_snapshot("tmpl1:default", _spec(provider_options={"network_policy": policy}))
        assert FakeApiClient.calls == [] and FakeSandbox.instances == []

    async def test_a_network_policy_that_replaces_the_configured_network_is_warned_about_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        provider = E2BProvider(create={"template": "base", "network": {"deny_out": ["10.0.0.0/8"]}})
        policy = {"defaultAction": "allow"}
        with caplog.at_level("WARNING"):
            handle = await provider.create(_spec(provider_options={"network_policy": policy}))
            await provider.create(_spec(provider_options={"network_policy": policy}))
            await provider.create(_spec())
        # The operator's deny_out is gone from the sandbox with the policy, and kept without one.
        assert handle.raw.create_kwargs["network"] == {}
        assert handle.raw.create_kwargs["allow_internet_access"] is True
        assert FakeSandbox.instances[-1].create_kwargs["network"] == {"deny_out": ["10.0.0.0/8"]}
        assert FakeSandbox.instances[-1].create_kwargs["allow_internet_access"] is True
        assert sum("replaces create.network" in record.getMessage() for record in caplog.records) == 1

    async def test_a_deny_by_default_network_policy_maps_to_deny_all_but_the_allowed(self) -> None:
        provider = E2BProvider(create={"template": "base", "allow_internet_access": True})
        policy = {"defaultAction": "deny", "egress": [{"action": "allow", "target": "10.0.0.5"}]}
        handle = await provider.create(_spec(provider_options={"network_policy": policy}))
        assert handle.raw.create_kwargs["network"] == {"deny_out": ["0.0.0.0/0"], "allow_out": ["10.0.0.5"]}
        assert handle.raw.create_kwargs["allow_internet_access"] is False

    async def test_an_allow_by_default_network_policy_denies_only_the_denied(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        policy = {"defaultAction": "allow", "egress": [{"action": "deny", "target": "169.254.169.254"}]}
        handle = await provider.create(_spec(provider_options={"network_policy": policy}))
        assert handle.raw.create_kwargs["network"] == {"deny_out": ["169.254.169.254"]}
        assert handle.raw.create_kwargs["allow_internet_access"] is True

    @pytest.mark.parametrize(
        "policy",
        [
            {"defaultAction": "block"},
            {"egress": [{"action": "allow"}]},
            {"ingress": []},
            "deny",
            # E2B's deny list takes addresses only.
            {"defaultAction": "allow", "egress": [{"action": "deny", "target": "example.com"}]},
            # Allow entries override the blanket deny, so the deny inside the allowed range would be dropped.
            {
                "defaultAction": "deny",
                "egress": [{"action": "deny", "target": "10.1.0.0/16"}, {"action": "allow", "target": "10.0.0.0/8"}],
            },
        ],
    )
    async def test_a_network_policy_it_cannot_express_is_refused(self, policy: object) -> None:
        provider = E2BProvider(create={"template": "base"})
        with pytest.raises(ValueError, match="network_policy"):
            await provider.create(_spec(provider_options={"network_policy": policy}))
        assert FakeSandbox.instances == []

    async def test_a_fork_through_the_rest_create_sends_the_network_policy(self) -> None:
        provider = E2BProvider(create={"template": "base"}, snapshots={"keep_guest_clock": True})
        policy = {"defaultAction": "deny", "egress": [{"action": "allow", "target": "10.0.0.0/8"}]}
        await provider.create_from_snapshot("tmpl7:default", _spec(provider_options={"network_policy": policy}))
        assert FakeApiClient.calls[-1]["json"]["allow_internet_access"] is False
        assert FakeApiClient.calls[-1]["json"]["network"] == {"denyOut": ["0.0.0.0/0"], "allowOut": ["10.0.0.0/8"]}


# --------------------------------------------------------------------------
# Command deadlines, leftovers and unreachable sandboxes
# --------------------------------------------------------------------------


class TestCommandDeadline:
    async def test_every_command_carries_a_marker_for_its_leftover_processes(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        await provider.exec(handle, "true")
        await provider.exec(handle, "true")
        markers = [call["envs"]["NEMO_GYM_E2B_EXEC"] for call in handle.raw.exec_calls]
        assert len(set(markers)) == 2 and all(re.fullmatch(r"[0-9a-f]{32}", marker) for marker in markers)

    async def test_a_command_that_runs_out_its_deadline_exits_124_and_its_leftovers_are_killed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Exec start, run start, then the timeout seen at 99.5% of 60 s by the run (not reattached) and by exec.
        clock = iter([0.0, 0.0, 59.7, 59.7])
        monkeypatch.setattr(e2b_provider, "monotonic", lambda: next(clock))
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [FakeTimeout("deadline exceeded")]

        result = await provider.exec(handle, "sleep 999", timeout_s=60)

        assert (result.return_code, result.error_type) == (124, "timeout")
        assert handle.raw.connect_calls == [], "a timeout at the deadline is final, not reattached"
        marker = handle.raw.exec_calls[0]["envs"]["NEMO_GYM_E2B_EXEC"]
        cleanup = handle.raw.exec_calls[1]
        assert cleanup["user"] == "root" and f"NEMO_GYM_E2B_EXEC={marker}" in cleanup["cmd"]
        assert "kill -- -" not in cleanup["cmd"], "never by process group: envd shares it"
        assert "NEMO_GYM_E2B_EXEC" not in (cleanup.get("envs") or {}), "the cleanup must not kill itself"

    async def test_the_leftover_kill_script_kills_only_marked_processes(self, tmp_path: Path) -> None:
        """Run the real script against this machine's /proc: a marked child dies, an unmarked one survives."""
        import os
        import shutil
        import subprocess

        if shutil.which("bash") is None or not Path("/proc/self/environ").exists():
            pytest.skip("needs bash and /proc")
        marker = "NEMO_GYM_E2B_EXEC=test" + os.urandom(4).hex()
        marked = subprocess.Popen(["sleep", "60"], env={**os.environ, marker.split("=")[0]: marker.split("=")[1]})
        unmarked = subprocess.Popen(["sleep", "60"])
        try:
            script = e2b_provider._KILL_MARKED_SCRIPT.format(marker=marker)
            subprocess.run(["bash", "-c", script], check=True, timeout=30)
            assert marked.wait(timeout=10) == -9
            assert unmarked.poll() is None
        finally:
            for process in (marked, unmarked):
                process.kill()
                process.wait()

    async def test_early_timeouts_past_the_reattach_attempts_stay_an_error(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [FakeTimeout("stream open timed out")] * 3
        with pytest.raises(TimeoutError, match="stream open timed out"):
            await provider.exec(handle, "true", timeout_s=60)
        assert len(handle.raw.connect_calls) == 2
        assert len(handle.raw.exec_calls) == 1, "no leftover kill for a command that did not run out its deadline"

    async def test_an_unreachable_sandbox_is_its_own_error_on_exec(self) -> None:
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        handle.raw.wait_outcomes = [FakeUnreachable("sandbox could not be reached")] * 3
        with pytest.raises(E2BSandboxUnreachableError, match="could not reach"):
            await provider.exec(handle, "true")
        assert len(handle.raw.connect_calls) == 2, "reattached by pid, never started again"
        assert len(handle.raw.exec_calls) == 1

    async def test_idempotent_operations_retry_an_unreachable_sandbox(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = E2BProvider(operations={"retries": 2, "retry_delay_s": 0.0})
        calls = []

        async def flaky_connect(sandbox_id, **kwargs):
            calls.append(sandbox_id)
            if len(calls) == 1:
                raise FakeUnreachable("sandbox could not be reached")
            if len(calls) == 2:
                raise FakeSdkError("502: sandbox could not be reached", status_code=502)
            return FakeSandbox(sandbox_id=sandbox_id)

        monkeypatch.setattr(FakeSandbox, "connect", flaky_connect)
        handle = await provider.connect({"sandbox_id": "sbx-9"})
        assert handle.sandbox_id == "sbx-9" and len(calls) == 3


async def test_create_waits_until_a_new_sandbox_is_reachable(monkeypatch: pytest.MonkeyPatch) -> None:
    # AgentENV can report a sandbox created while its gateway still answers 502 "could not be reached".
    monkeypatch.setattr(e2b_provider, "REACHABLE_RETRY_DELAY_S", 0.0)
    outcomes = [FakeUnreachable("502: The sandbox could not be reached"), FakeUnreachable("502: unreachable")]
    original_run = FakeCommands.run

    async def flaky_run(self, **kwargs):
        if kwargs.get("cmd") == "true" and outcomes:
            self._sandbox.exec_calls.append(kwargs)
            raise outcomes.pop(0)
        return await original_run(self, **kwargs)

    monkeypatch.setattr(FakeCommands, "run", flaky_run)
    provider = E2BProvider(create={"template": "base", "reachable_timeout_s": 30})
    handle = await provider.create(_spec(ttl_s=60))
    assert [call["cmd"] for call in handle.raw.exec_calls] == ["true", "true", "true"]
    assert not handle.raw.killed


async def test_a_sandbox_still_unreachable_at_the_deadline_is_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e2b_provider, "REACHABLE_RETRY_DELAY_S", 0.0)
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr(e2b_provider, "monotonic", lambda: next(clock))

    async def unreachable(self, **kwargs):
        self._sandbox.exec_calls.append(kwargs)
        raise FakeUnreachable("502: The sandbox could not be reached")

    monkeypatch.setattr(FakeCommands, "run", unreachable)
    provider = E2BProvider(create={"template": "base", "reachable_timeout_s": 25})
    with pytest.raises(E2BCreateError, match="could not be reached within 25s"):
        await provider.create(_spec(ttl_s=60))
    sandbox = FakeSandbox.instances[-1]
    assert sandbox.killed
    assert 1 <= len(sandbox.exec_calls) <= 3


async def test_a_cancelled_create_drops_the_lease_and_kills_the_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    probing = asyncio.Event()

    async def hanging(self, **kwargs):
        probing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(FakeCommands, "run", hanging)
    provider = E2BProvider(create={"template": "base", "renew_ttl_s": 30.0, "reachable_timeout_s": 30})
    create = asyncio.create_task(provider.create(_spec(ttl_s=60)))
    async with asyncio.timeout(10):
        await probing.wait()
    create.cancel()
    with pytest.raises(asyncio.CancelledError):
        await create
    # No handle reached the caller: the lease stops at once, and the kill runs off the cancel's path.
    assert provider._leases == {}
    async with asyncio.timeout(10):
        await provider.aclose()
    assert FakeSandbox.instances[-1].killed


async def test_a_create_cancelled_through_a_cancel_scope_still_kills_the_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Gym cancels request work through an anyio cancel scope, which also cancels every later await of the cancelled
    # task: a kill awaited there would end at its first suspension. The kill has to run in a task of its own, and
    # ``aclose`` has to wait for it.
    probing = asyncio.Event()

    async def hanging(self, **kwargs):
        probing.set()
        await asyncio.Event().wait()

    original_kill = FakeSandbox.kill

    async def suspending_kill(self, **kwargs):
        await asyncio.sleep(0.05)
        return await original_kill(self, **kwargs)

    monkeypatch.setattr(FakeCommands, "run", hanging)
    monkeypatch.setattr(FakeSandbox, "kill", suspending_kill)
    provider = E2BProvider(create={"template": "base", "renew_ttl_s": 30.0, "reachable_timeout_s": 30})
    async with anyio.create_task_group() as group:
        group.start_soon(provider.create, _spec(ttl_s=60))
        async with asyncio.timeout(10):
            await probing.wait()
        group.cancel_scope.cancel()
    assert provider._leases == {}
    assert not FakeSandbox.instances[-1].killed, "the kill is still running when the cancelled create returns"
    async with asyncio.timeout(10):
        await provider.aclose()
    assert FakeSandbox.instances[-1].killed


@pytest.mark.parametrize("name", ["e2b.yaml", "agentenv.yaml"])
def test_the_shipped_configs_build_a_provider(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from omegaconf import OmegaConf

    for variable in ("E2B_API_KEY", "E2B_API_URL", "E2B_SANDBOX_URL"):
        monkeypatch.delenv(variable, raising=False)
    configs = Path(e2b_provider.__file__).parent / "configs"
    loaded = OmegaConf.load(configs / name)
    if name == "agentenv.yaml":
        # It holds only what AgentENV changes and pulls in e2b.yaml for the rest, as the config loader merges them.
        assert list(loaded.config_paths) == ["nemo_gym/sandbox/providers/e2b/configs/e2b.yaml"]
        loaded = OmegaConf.merge(OmegaConf.load(configs / "e2b.yaml"), loaded)
    config = OmegaConf.to_container(loaded, resolve=True)
    # An unknown or misspelt key fails here, not when a job starts.
    provider = E2BProvider(**config["sandbox"]["e2b"])
    assert (provider._create.network_rule, provider._create.allowed_hosts) == ("model_only", ())
    assert provider._create.allow_internet_access is None
    if name == "agentenv.yaml":
        assert provider._create.renew_ttl_s == 1200.0 and provider._create.reachable_timeout_s == 120.0
        assert provider._create.timeout_s == 10800.0 and provider._create.auto_resume is False
        assert provider._create.restore_login_env and provider._exec.user == "root"
        assert provider._snapshots.keep_guest_clock and provider._snapshots.send_names
        assert not provider._snapshots.list_by_name, "a checkpoint release must not wait for the cell's listing"
        assert provider._operations.new_sandbox_grace_s == 15.0
    else:
        assert not provider._create.restore_login_env and provider._create.renew_ttl_s is None
        assert not provider._snapshots.send_names and not provider._snapshots.list_by_name


async def test_only_unreachable_is_waited_out_after_a_create(monkeypatch: pytest.MonkeyPatch) -> None:
    async def failing(self, **kwargs):
        raise FakeSdkError("500: envd crashed", status_code=500)

    monkeypatch.setattr(FakeCommands, "run", failing)
    provider = E2BProvider(create={"template": "base", "reachable_timeout_s": 30})
    with pytest.raises(E2BCreateError, match="envd crashed"):
        await provider.create(_spec(ttl_s=60))
    assert FakeSandbox.instances[-1].killed


async def test_without_a_reachable_timeout_create_runs_no_command() -> None:
    handle = await E2BProvider(create={"template": "base"}).create(_spec(ttl_s=60))
    assert handle.raw.exec_calls == []


# --------------------------------------------------------------------------
# Login-shell hook: commands keep the PATH their image declares
# --------------------------------------------------------------------------


_HOOK_WRITE = {"path": _LOGIN_ENV_HOOK_PATH, "data": _LOGIN_ENV_HOOK, "user": "root"}


class TestLoginEnvHook:
    async def test_create_writes_the_hook_as_root(self) -> None:
        handle = await E2BProvider(create={"template": "base", "restore_login_env": True}).create(_spec())
        assert handle.raw.file_write_calls == [_HOOK_WRITE]

    async def test_create_from_a_snapshot_writes_it_too(self) -> None:
        provider = E2BProvider(create={"template": "base", "restore_login_env": True})
        source = await provider.create(_spec())
        snapshot_id = await provider.snapshot(source)
        restored = await provider.create_from_snapshot(snapshot_id, _spec())
        assert restored.raw.file_write_calls == [_HOOK_WRITE]

    async def test_it_is_written_after_the_sandbox_is_reachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        order: list[str] = []
        original_run, original_write = FakeCommands.run, FakeFiles.write

        async def run(self, **kwargs):
            order.append("probe")
            return await original_run(self, **kwargs)

        async def write(self, path, data, **kwargs):
            order.append("hook")
            return await original_write(self, path, data, **kwargs)

        monkeypatch.setattr(FakeCommands, "run", run)
        monkeypatch.setattr(FakeFiles, "write", write)
        await E2BProvider(create={"template": "base", "reachable_timeout_s": 30, "restore_login_env": True}).create(
            _spec()
        )
        assert order == ["probe", "hook"]

    async def test_by_default_no_hook_is_written(self) -> None:
        # Opt-in: a config that never asked for the hook keeps its login shells as the template has them.
        handle = await E2BProvider(create={"template": "base"}).create(_spec())
        assert handle.raw.file_write_calls == []

    async def test_a_write_answered_not_found_in_the_grace_period_is_repeated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _with_grace(monkeypatch)
        failures = [FakeSandboxNotFound("sandbox assignment not found"), _unparsed_404()]
        original_write = FakeFiles.write

        async def flaky_write(self, path, data, **kwargs):
            if failures:
                raise failures.pop(0)
            return await original_write(self, path, data, **kwargs)

        monkeypatch.setattr(FakeFiles, "write", flaky_write)
        provider = E2BProvider(create={"template": "base", "restore_login_env": True}, operations={"retries": 0})
        handle = await provider.create(_spec())
        assert handle.raw.files_written == {_LOGIN_ENV_HOOK_PATH: _LOGIN_ENV_HOOK} and not handle.raw.killed

    async def test_a_write_still_not_found_when_the_grace_period_ends_fails_the_create(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _with_grace(monkeypatch)
        writes = 0

        async def missing_write(self, path, data, **kwargs):
            nonlocal writes
            writes += 1
            raise FakeSandboxNotFound("sandbox assignment not found")

        monkeypatch.setattr(FakeFiles, "write", missing_write)
        provider = E2BProvider(
            create={"template": "base", "restore_login_env": True},
            operations={"retries": 0, "new_sandbox_grace_s": 0.05},
        )
        async with asyncio.timeout(10):
            with pytest.raises(E2BCreateError, match="login-shell hook .* could not be written"):
                await provider.create(_spec())
        assert writes > 1 and FakeSandbox.instances[-1].kill_calls

    async def test_a_write_not_found_outside_the_grace_period_fails_at_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        writes = 0

        async def missing_write(self, path, data, **kwargs):
            nonlocal writes
            writes += 1
            raise FakeSandboxNotFound("no such sandbox")

        monkeypatch.setattr(FakeFiles, "write", missing_write)
        provider = E2BProvider(create={"template": "base", "restore_login_env": True})
        with pytest.raises(E2BCreateError, match="could not be written"):
            await provider.create(_spec())
        assert writes == 1

    async def test_a_transient_write_failure_is_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        failures = [FakeUnreachable("502: The sandbox could not be reached")]
        original_write = FakeFiles.write

        async def flaky_write(self, path, data, **kwargs):
            if failures:
                raise failures.pop(0)
            return await original_write(self, path, data, **kwargs)

        monkeypatch.setattr(FakeFiles, "write", flaky_write)
        provider = E2BProvider(
            create={"template": "base", "restore_login_env": True}, operations={"retry_delay_s": 0.0}
        )
        handle = await provider.create(_spec())
        assert handle.raw.files_written == {_LOGIN_ENV_HOOK_PATH: _LOGIN_ENV_HOOK}
        assert not handle.raw.killed

    async def test_a_sandbox_whose_hook_cannot_be_written_is_killed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def failing_write(self, path, data, **kwargs):
            raise FakeSdkError("500: envd crashed", status_code=500)

        monkeypatch.setattr(FakeFiles, "write", failing_write)
        provider = E2BProvider(
            create={"template": "base", "renew_ttl_s": 60.0, "restore_login_env": True},
            operations={"retries": 1, "retry_delay_s": 0.0},
        )
        try:
            with pytest.raises(E2BCreateError, match="login-shell hook .* could not be written: 500: envd crashed"):
                await provider.create(_spec())
            sandbox = FakeSandbox.instances[-1]
            assert sandbox.killed
            assert provider._leases == {}
        finally:
            await provider.aclose()

    @pytest.mark.parametrize("invalid", ["yes", 1, None])
    def test_restore_login_env_must_be_a_boolean(self, invalid: object) -> None:
        with pytest.raises(ValueError, match="restore_login_env must be a boolean"):
            E2BProvider(create={"template": "base", "restore_login_env": invalid})


def _source_hook(tmp_path: Path, shell: list[str], script: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Run ``script`` in ``shell`` started with exactly ``env``; ``$HOOK`` names the hook file."""
    hook = tmp_path / "zz-nemo-gym-env.sh"
    hook.write_text(_LOGIN_ENV_HOOK)
    return subprocess.run(
        ["env", "-i", *(f"{name}={value}" for name, value in env.items()), f"HOOK={hook}", *shell, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )


_TRICKY_VALUE = "a b 'c' \"d\" $e `f` \\g\nline two"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
class TestLoginEnvHookScript:
    """The hook itself, sourced by a real bash after a profile that reset PATH and changed variables."""

    # What Debian's /etc/profile does to a root login shell, plus a variable the profile overrides.
    _PROFILE = 'PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; export PATH; IMG_VAR=profile; '
    _PRINT = 'printf "%s\\0%s\\0%s" "$PATH" "$IMG_VAR" "${PROFILE_ONLY-unset}"'

    def _run(self, tmp_path: Path, script: str) -> list[str]:
        env = {"PATH": "/usr/local/go/bin:/usr/bin:/bin", "IMG_VAR": _TRICKY_VALUE, "GOPATH": "/go"}
        result = _source_hook(tmp_path, ["bash"], script, env)
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        return result.stdout.split("\0")

    def test_restores_the_starting_path_first_and_keeps_what_the_profile_added(self, tmp_path: Path) -> None:
        path, _, _ = self._run(tmp_path, self._PROFILE + '. "$HOOK"; ' + self._PRINT)
        assert path == "/usr/local/go/bin:/usr/bin:/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/sbin"

    def test_restores_variables_byte_for_byte_and_keeps_ones_the_profile_added(self, tmp_path: Path) -> None:
        script = self._PROFILE + "export PROFILE_ONLY=kept; " + '. "$HOOK"; ' + self._PRINT
        _, value, profile_only = self._run(tmp_path, script)
        assert value == _TRICKY_VALUE
        assert profile_only == "kept"

    def test_sourcing_it_twice_changes_nothing(self, tmp_path: Path) -> None:
        once = self._run(tmp_path, self._PROFILE + '. "$HOOK"; ' + self._PRINT)
        twice = self._run(tmp_path, self._PROFILE + '. "$HOOK"; . "$HOOK"; ' + self._PRINT)
        assert once == twice

    def test_a_variable_the_shell_cannot_set_does_not_end_a_shell_that_exits_on_errors(self, tmp_path: Path) -> None:
        # An inherited SHELLOPTS turns errexit on, and is itself read-only: setting it would end the shell, and so
        # would the failed export of a name that is no identifier.
        env = {
            "PATH": "/usr/bin:/bin",
            "SHELLOPTS": "braceexpand:errexit:hashall:interactive-comments",
            "NOT-A-NAME": "x",
            "KEPT": "start",
        }
        result = _source_hook(tmp_path, ["bash"], 'KEPT=profile; . "$HOOK"; printf %s "$KEPT"', env)
        assert (result.returncode, result.stdout, result.stderr) == (0, "start", "")

    def test_leaves_no_variables_of_its_own(self, tmp_path: Path) -> None:
        assert self._run(tmp_path, '. "$HOOK"; compgen -v __ng_ || true') == [""]


@pytest.mark.skipif(shutil.which("dash") is None, reason="needs dash")
def test_login_env_hook_returns_quietly_in_a_shell_that_is_not_bash(tmp_path: Path) -> None:
    result = _source_hook(tmp_path, ["dash"], '. "$HOOK"; echo "rc=$? PATH=$PATH"', {"PATH": "/usr/bin:/bin"})
    assert (result.returncode, result.stdout, result.stderr) == (0, "rc=0 PATH=/usr/bin:/bin\n", "")


# --------------------------------------------------------------------------
# A new sandbox's first seconds: AgentENV can answer 404 "assignment not found" for a sandbox that runs
# --------------------------------------------------------------------------


class TestNewSandboxGrace:
    async def test_the_probe_waits_out_a_404_and_create_keeps_the_lease(self, monkeypatch, caplog) -> None:
        _with_grace(monkeypatch)
        monkeypatch.setattr(e2b_provider, "REACHABLE_RETRY_DELAY_S", 0.0)
        outcomes = [FakeSandboxNotFound("sandbox assignment not found"), _unparsed_404()]
        original_run = FakeCommands.run

        async def flaky_run(self, **kwargs):
            if kwargs.get("cmd") == "true" and outcomes:
                self._sandbox.exec_calls.append(kwargs)
                raise outcomes.pop(0)
            return await original_run(self, **kwargs)

        monkeypatch.setattr(FakeCommands, "run", flaky_run)
        provider = E2BProvider(create={"template": "base", "reachable_timeout_s": 30, "renew_ttl_s": 60})
        try:
            with caplog.at_level("INFO"):
                handle = await provider.create(_spec(ttl_s=600))
            assert [call["cmd"] for call in handle.raw.exec_calls] == ["true", "true", "true"]
            assert not handle.raw.killed and handle.sandbox_id in provider._leases
            assert sum("not routable yet" in r.getMessage() for r in caplog.records) == 2
        finally:
            await provider.aclose()

    async def test_an_unreachable_new_sandbox_is_killed_once_the_kill_finds_it(self, monkeypatch, caplog) -> None:
        _with_grace(monkeypatch)
        monkeypatch.setattr(e2b_provider, "REACHABLE_RETRY_DELAY_S", 0.0)

        async def not_found(self, **kwargs):
            raise FakeSdkError("500: envd crashed", status_code=500)

        monkeypatch.setattr(FakeCommands, "run", not_found)
        original_create = FakeSandbox.create

        async def create(**kwargs):
            sandbox = await original_create(**kwargs)
            sandbox.kill_outcomes = [_unparsed_404(), _unparsed_404(), True]
            return sandbox

        monkeypatch.setattr(FakeSandbox, "create", create)
        provider = E2BProvider(create={"template": "base", "reachable_timeout_s": 30}, operations={"retries": 0})
        with caplog.at_level("WARNING"), pytest.raises(E2BCreateError, match="could not be reached"):
            await provider.create(_spec(ttl_s=60))
        sandbox = FakeSandbox.instances[-1]
        assert sandbox.killed and len(sandbox.kill_calls) == 3
        assert FakeApiClient.get_calls == [], "no gone verdict from a lookup during the grace period"
        assert any(
            "did not become reachable" in r.getMessage() and "envd crashed" in r.getMessage() for r in caplog.records
        )

    async def test_close_in_the_grace_period_retries_a_kill_answered_with_an_empty_404(self, monkeypatch) -> None:
        _with_grace(monkeypatch)
        provider = E2BProvider(create={"template": "base"}, operations={"retries": 0})
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [_unparsed_404(), False, True]
        FakeApiClient.get_response = FakeHttpResponse(404, "")

        await provider.close(handle)

        assert sandbox.killed and len(sandbox.kill_calls) == 3 and handle.raw is None
        assert FakeApiClient.get_calls == []

    async def test_after_the_grace_period_an_empty_404_lookup_settles_gone(self, monkeypatch) -> None:
        _with_grace(monkeypatch)
        provider = E2BProvider(create={"template": "base"}, operations={"retries": 0, "new_sandbox_grace_s": 0.0})
        handle = await provider.create(_spec())
        sandbox = handle.raw
        sandbox.kill_outcomes = [_unparsed_404()]
        sandbox.running = False
        FakeApiClient.get_response = FakeHttpResponse(404, "")

        await provider.close(handle)

        assert len(sandbox.kill_calls) == 1 and not sandbox.killed and handle.raw is None

    async def test_a_restored_sandbox_gets_the_grace_period(self, monkeypatch) -> None:
        _with_grace(monkeypatch)
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create_from_snapshot("tmpl7:default", _spec())
        sandbox = handle.raw
        # Not found at first, and its status says so too: only the grace period makes close try again.
        sandbox.kill_outcomes = [False, True]
        sandbox.running = False

        await provider.close(handle)

        assert handle.raw is None and sandbox.killed and len(sandbox.kill_calls) == 2

    async def test_status_of_a_new_sandbox_not_found_is_unknown(self, monkeypatch) -> None:
        _with_grace(monkeypatch)
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())
        handle.raw.running = False
        assert await provider.status(handle) is SandboxStatus.UNKNOWN

    async def test_a_snapshot_in_the_grace_period_is_not_declared_gone(self, monkeypatch) -> None:
        _with_grace(monkeypatch)
        provider = E2BProvider(create={"template": "base"})
        handle = await provider.create(_spec())

        async def unparsed_reply(name=None, **kwargs):
            raise _unparsed_404()

        monkeypatch.setattr(handle.raw, "create_snapshot", unparsed_reply)
        FakeApiClient.get_response = FakeHttpResponse(404, "")
        with pytest.raises(json.JSONDecodeError):
            await provider.snapshot(handle)
        assert FakeApiClient.get_calls == []


class TestLeaseRenewalNoise:
    async def test_a_lease_dropped_during_a_round_is_not_renewed(self) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        handle = await provider.create(_spec())
        try:
            [(sandbox_id, lease)] = list(provider._leases.items())  # the round's snapshot of held leases
            provider._leases.pop(sandbox_id)  # then a close drops it before its batch comes up
            await provider._renew_lease(sandbox_id, lease)
            assert handle.raw.set_timeout_calls == []
        finally:
            await provider.aclose()

    async def test_a_sandbox_being_killed_drops_its_lease_at_info(self, caplog) -> None:
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        handle = await provider.create(_spec())
        try:
            handle.raw.set_timeout_outcomes.append(
                FakeSdkError(f"500: sandbox {handle.sandbox_id} is in invalid state Killing", status_code=500)
            )
            with caplog.at_level("INFO"):
                await provider._renew_leases()
                await provider._renew_leases()
            assert handle.raw.set_timeout_calls == [60]
            assert not [r for r in caplog.records if r.levelname == "WARNING"]
            assert any("is being killed" in r.getMessage() for r in caplog.records)
        finally:
            await provider.aclose()

    async def test_a_renewal_not_found_in_the_grace_period_keeps_the_lease(self, monkeypatch) -> None:
        _with_grace(monkeypatch)
        provider = E2BProvider(create={"template": "base", "renew_ttl_s": 60.0})
        handle = await provider.create(_spec())
        try:
            # Two misses in a row end a lease after the grace period; inside it they do not count.
            handle.raw.set_timeout_outcomes.extend(
                [
                    FakeSandboxNotFound("sandbox assignment not found"),
                    FakeSandboxNotFound("sandbox assignment not found"),
                ]
            )
            for _ in range(3):
                await provider._renew_leases()
            assert handle.raw.set_timeout_calls == [60, 60, 60]
            assert handle.sandbox_id in provider._leases
        finally:
            await provider.aclose()


def _installed_sdk_502s() -> tuple[types.ModuleType, Exception, Exception]:
    """The installed SDK, and the errors its own mappers make of a 502 on a command stream and on the files API."""
    e2b = pytest.importorskip("e2b", reason="e2b optional sandbox dependency is not installed")
    import httpx
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError
    from e2b.envd.api import handle_envd_api_exception
    from e2b.envd.rpc import handle_rpc_exception

    return (
        e2b,
        handle_rpc_exception(ConnectError(Code.UNAVAILABLE, "HTTP 502")),
        handle_envd_api_exception(httpx.Response(502)),
    )


def _fake_sdk_with_installed_errors(e2b: types.ModuleType) -> types.SimpleNamespace:
    """The fake SDK, with the timeout and unreachable errors of the installed one (which may have no unreachable)."""
    sdk = _fake_sdk()
    sdk.TimeoutException = e2b.TimeoutException
    sdk.exceptions = e2b.exceptions
    del sdk.SandboxUnreachableException
    if hasattr(e2b, "SandboxUnreachableException"):
        sdk.SandboxUnreachableException = e2b.SandboxUnreachableException
    return sdk


class TestGateway502OnTheInstalledSdk:
    """A 502 from the gateway, as the installed SDK's own mappers raise it: no fake error class."""

    def test_both_502s_count_as_unreachable(self) -> None:
        e2b, stream_502, files_502 = _installed_sdk_502s()
        assert e2b_provider._is_unreachable(stream_502, e2b)
        assert e2b_provider._is_unreachable(files_502, e2b)

    def test_the_sdks_other_timeouts_do_not_count_as_unreachable(self) -> None:
        e2b, _, _ = _installed_sdk_502s()
        from connectrpc.code import Code
        from connectrpc.errors import ConnectError
        from e2b.envd.rpc import handle_rpc_exception
        from e2b.exceptions import format_request_timeout_error

        for error in (
            handle_rpc_exception(ConnectError(Code.DEADLINE_EXCEEDED, "deadline exceeded")),
            handle_rpc_exception(ConnectError(Code.CANCELED, "canceled")),
            format_request_timeout_error(),
        ):
            assert isinstance(error, e2b.TimeoutException)
            assert not e2b_provider._is_unreachable(error, e2b)

    async def test_create_waits_out_a_502_on_the_reachability_probe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        e2b, stream_502, _ = _installed_sdk_502s()
        monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", lambda: _fake_sdk_with_installed_errors(e2b))
        monkeypatch.setattr(e2b_provider, "REACHABLE_RETRY_DELAY_S", 0.0)
        outcomes = [stream_502, stream_502]
        original_run = FakeCommands.run

        async def flaky_run(self, **kwargs):
            if kwargs.get("cmd") == "true" and outcomes:
                self._sandbox.exec_calls.append(kwargs)
                raise outcomes.pop(0)
            return await original_run(self, **kwargs)

        monkeypatch.setattr(FakeCommands, "run", flaky_run)
        provider = E2BProvider(create={"template": "base", "reachable_timeout_s": 30})
        handle = await provider.create(_spec(ttl_s=60))
        assert [call["cmd"] for call in handle.raw.exec_calls] == ["true", "true", "true"]
        assert not handle.raw.killed

    async def test_create_writes_the_login_shell_hook_again_after_a_502(self, monkeypatch: pytest.MonkeyPatch) -> None:
        e2b, _, files_502 = _installed_sdk_502s()
        monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", lambda: _fake_sdk_with_installed_errors(e2b))
        outcomes = [files_502]
        original_write = FakeFiles.write
        attempts = []

        async def flaky_write(self, path, data, **kwargs):
            attempts.append(path)
            if outcomes:
                raise outcomes.pop(0)
            return await original_write(self, path, data, **kwargs)

        monkeypatch.setattr(FakeFiles, "write", flaky_write)
        provider = E2BProvider(
            create={"template": "base", "restore_login_env": True}, operations={"retries": 2, "retry_delay_s": 0.0}
        )
        handle = await provider.create(_spec())
        assert attempts == [_LOGIN_ENV_HOOK_PATH] * 2
        assert handle.raw.files_written[_LOGIN_ENV_HOOK_PATH] == _LOGIN_ENV_HOOK and not handle.raw.killed

    async def test_a_hook_write_that_keeps_getting_502_fails_after_its_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        e2b, _, files_502 = _installed_sdk_502s()
        monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", lambda: _fake_sdk_with_installed_errors(e2b))
        attempts = []

        async def failing_write(self, path, data, **kwargs):
            attempts.append(path)
            raise files_502

        monkeypatch.setattr(FakeFiles, "write", failing_write)
        provider = E2BProvider(
            create={"template": "base", "restore_login_env": True}, operations={"retries": 2, "retry_delay_s": 0.0}
        )
        with pytest.raises(E2BCreateError, match="login-shell hook .* could not be written"):
            await provider.create(_spec())
        assert len(attempts) == 3 and FakeSandbox.instances[-1].killed

    async def test_a_502_on_a_command_is_raised_as_unreachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        e2b, stream_502, _ = _installed_sdk_502s()
        monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", lambda: _fake_sdk_with_installed_errors(e2b))
        provider = E2BProvider(create={"template": "base"}, exec={"background": False})
        handle = await provider.create(_spec())
        handle.raw.exec_behaviour = stream_502
        with pytest.raises(E2BSandboxUnreachableError, match="could not reach sandbox"):
            await provider.exec(handle, "ls", timeout_s=60)


# --------------------------------------------------------------------------
# Idle policy (create.idle_policy)
# --------------------------------------------------------------------------


class FakeGone(Exception):
    """What a gateway answers (410) for a request to a sandbox that is not running."""


class FakeRemote:
    """Server-side state shared by every SDK object connected to one sandbox."""

    def __init__(self, sandbox_id: str, ttl: object) -> None:
        self.sandbox_id = sandbox_id
        self.state = "running"
        self.ttl = ttl
        self.events: list[tuple] = []
        self.files: dict[str, bytes] = {}
        self.active = 0
        self.violations: list[str] = []
        self.pause_delay = 0.0
        self.pause_outcomes: list[object] = []
        self.connect_outcomes: list[object] = []
        self.command_delay = 0.0
        # The request timeout the SDK keeps on the connection from create or connect.
        self.request_timeout: object = None

    def require_running(self, what: str) -> None:
        if self.state != "running":
            raise FakeGone(f"410: {what} on a {self.state} sandbox")


class RemoteFakeCommands:
    def __init__(self, remote: FakeRemote) -> None:
        self._remote = remote

    async def run(self, **kwargs):
        _reject_connection_params("Commands.run", kwargs)
        remote = self._remote
        remote.require_running("exec")
        remote.active += 1
        remote.events.append(("exec", kwargs["cmd"]))
        try:
            await asyncio.sleep(remote.command_delay)
        finally:
            remote.active -= 1
        if remote.state != "running":
            remote.violations.append(f"sandbox {remote.state} while {kwargs['cmd']!r} ran")
        return FakeCommandResult(stdout=kwargs["cmd"])


class RemoteFakeFiles:
    def __init__(self, remote: FakeRemote) -> None:
        self._remote = remote

    async def write(self, path, data, **kwargs):
        _reject_connection_params("Filesystem.write", kwargs)
        self._remote.require_running("write")
        self._remote.events.append(("write", path))
        self._remote.files[path] = data if isinstance(data, bytes) else str(data).encode()

    async def read(self, path, **kwargs):
        _reject_connection_params("Filesystem.read", kwargs)
        self._remote.require_running("read")
        self._remote.events.append(("read", path))
        return self._remote.files[path]


class RemoteFakeSandbox:
    """E2B SDK sandbox against a gateway: pause is synchronous, a paused sandbox
    refuses data-plane requests, and connect resumes it and resets its TTL.
    Snapshots live in one store that every create can start from."""

    remotes: dict[str, FakeRemote] = {}
    connection_config = types.SimpleNamespace(debug=False)
    # Snapshot store: id -> the files of the sandbox it was taken from.
    snapshots: dict[str, dict[str, bytes]] = {}
    deleted_snapshots: list[str] = []
    # Every create's kwargs, in order, and scripted outcomes for the next ones.
    create_calls: list[dict] = []
    create_outcomes: list[object] = []
    create_delay = 0.0
    snapshot_outcomes: list[object] = []
    snapshot_delay = 0.0
    delete_outcomes: list[object] = []
    kill_outcomes: list[object] = []

    def __init__(self, remote: FakeRemote) -> None:
        self.remote = remote
        self.sandbox_id = remote.sandbox_id
        self.commands = RemoteFakeCommands(remote)
        self.files = RemoteFakeFiles(remote)
        self.connection_config = types.SimpleNamespace(debug=False, request_timeout=remote.request_timeout)

    @classmethod
    async def create(cls, **kwargs):
        cls.create_calls.append(kwargs)
        await asyncio.sleep(cls.create_delay)
        if cls.create_outcomes:
            outcome = cls.create_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
        remote = FakeRemote(f"sbx-{len(cls.remotes) + 1}", kwargs.get("timeout"))
        remote.request_timeout = kwargs.get("request_timeout")
        snapshot = cls.snapshots.get(kwargs.get("template"))
        if snapshot is not None:
            remote.files = dict(snapshot)
            remote.events.append(("restore", kwargs["template"]))
        else:
            remote.events.append(("create",))
        cls.remotes[remote.sandbox_id] = remote
        return cls(remote)

    async def create_snapshot(self, name=None, **kwargs):
        _reject_connection_params("Sandbox.create_snapshot", kwargs)
        remote = self.remote
        if remote.active:
            remote.violations.append("snapshot while a command ran")
        remote.require_running("snapshot")
        remote.events.append(("snapshot",))
        await asyncio.sleep(RemoteFakeSandbox.snapshot_delay)
        if RemoteFakeSandbox.snapshot_outcomes:
            outcome = RemoteFakeSandbox.snapshot_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
        snapshot_id = f"snap-{len(RemoteFakeSandbox.snapshots) + len(RemoteFakeSandbox.deleted_snapshots) + 1}"
        RemoteFakeSandbox.snapshots[snapshot_id] = dict(remote.files)
        return types.SimpleNamespace(snapshot_id=snapshot_id, names=[])

    @classmethod
    async def delete_snapshot(cls, snapshot_id, **kwargs) -> bool:
        if cls.delete_outcomes:
            outcome = cls.delete_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
        cls.deleted_snapshots.append(snapshot_id)
        return cls.snapshots.pop(snapshot_id, None) is not None

    @classmethod
    async def connect(cls, sandbox_id, **kwargs):
        remote = cls.remotes[sandbox_id]
        remote.events.append(("connect", kwargs.get("timeout")))
        if remote.connect_outcomes:
            outcome = remote.connect_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
        if remote.state == "killed":
            raise FakeSandboxNotFound(sandbox_id)
        remote.state = "running"
        remote.ttl = kwargs.get("timeout", 300)
        remote.request_timeout = kwargs.get("request_timeout")
        return cls(remote)

    def get_host(self, port: int) -> str:
        return f"{port}-{self.sandbox_id}.sandbox.test"

    async def pause(self, **kwargs) -> bool:
        _reject_connection_params("Sandbox.pause", kwargs)
        remote = self.remote
        remote.events.append(("pause",))
        if remote.active:
            remote.violations.append("pause while a command ran")
        if remote.pause_outcomes:
            outcome = remote.pause_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            if outcome is False:
                return False
        await asyncio.sleep(remote.pause_delay)
        was_paused = remote.state == "paused"
        remote.state = "paused"
        remote.events.append(("paused",))
        return not was_paused

    async def get_info(self, **kwargs):
        _reject_connection_params("Sandbox.get_info", kwargs)
        if self.remote.state == "killed":
            raise FakeSandboxNotFound(self.sandbox_id)
        return types.SimpleNamespace(state=self.remote.state)

    async def kill(self, **kwargs) -> bool:
        if RemoteFakeSandbox.kill_outcomes:
            outcome = RemoteFakeSandbox.kill_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
        self.remote.events.append(("kill",))
        self.remote.state = "killed"
        return True

    async def set_timeout(self, timeout, **kwargs) -> None:
        _reject_connection_params("Sandbox.set_timeout", kwargs)
        self.remote.events.append(("set_timeout", timeout))
        self.remote.ttl = timeout


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeRemote]:
    RemoteFakeSandbox.remotes = {}
    RemoteFakeSandbox.snapshots = {}
    RemoteFakeSandbox.deleted_snapshots = []
    RemoteFakeSandbox.create_calls = []
    RemoteFakeSandbox.create_outcomes = []
    RemoteFakeSandbox.create_delay = 0.0
    RemoteFakeSandbox.snapshot_outcomes = []
    RemoteFakeSandbox.snapshot_delay = 0.0
    RemoteFakeSandbox.delete_outcomes = []
    RemoteFakeSandbox.kill_outcomes = []
    sdk = _fake_sdk()
    sdk.AsyncSandbox = RemoteFakeSandbox
    monkeypatch.setattr(e2b_provider, "_require_e2b_sdk", lambda: sdk)
    return RemoteFakeSandbox.remotes


def _idle_provider(idle_s: float = 0.0, **create: object) -> E2BProvider:
    return E2BProvider(
        create={"template": "base", "idle_policy": "pause", "idle_timeout_s": idle_s, **create},
        exec={"background": False},
    )


def _kinds(remote: FakeRemote) -> list[str]:
    return [event[0] for event in remote.events]


class TestIdlePause:
    async def test_default_policy_never_pauses(self, gateway: dict[str, FakeRemote]) -> None:
        provider = E2BProvider(create={"template": "base"}, exec={"background": False})
        handle = await provider.create(_spec())
        await provider.exec(handle, "true")
        await asyncio.sleep(0.01)
        assert _kinds(gateway[handle.sandbox_id]) == ["create", "exec"]
        assert provider._states == {}

    async def test_create_parks_the_sandbox_until_its_first_command(
        self, gateway: dict[str, FakeRemote], caplog: pytest.LogCaptureFixture
    ) -> None:
        provider = _idle_provider()
        with caplog.at_level("DEBUG", logger=e2b_provider.__name__):
            handle = await provider.create(_spec(ttl_s=18000))
            remote = gateway[handle.sandbox_id]
            assert remote.state == "paused"
            result = await provider.exec(handle, "echo hi")
        assert (result.return_code, result.stdout) == (0, "echo hi")
        assert remote.events == [
            ("create",),
            ("pause",),
            ("paused",),
            ("connect", 18000),
            ("exec", "echo hi"),
            ("pause",),
            ("paused",),
        ]
        assert any(re.search(rf"paused {handle.sandbox_id} \(idle\) in", r.message) for r in caplog.records)
        assert any(re.search(rf"resumed {handle.sandbox_id} \(request\) in", r.message) for r in caplog.records)

    @pytest.mark.parametrize(("ttl_s", "expected"), [(None, 3600), (10.2, 11), (18000, 18000)])
    async def test_resume_restores_the_sandbox_ttl(
        self, gateway: dict[str, FakeRemote], ttl_s: float | None, expected: int
    ) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec(ttl_s=ttl_s))
        await provider.exec(handle, "true")
        remote = gateway[handle.sandbox_id]
        assert ("connect", expected) in remote.events
        assert remote.ttl == expected

    async def test_a_leased_sandbox_resumes_with_one_lease_under_the_lease_it_holds(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _idle_provider(renew_ttl_s=1200)
        handle = await provider.create(_spec(ttl_s=18000))
        remote = gateway[handle.sandbox_id]
        assert remote.ttl == 1200 and remote.state == "paused"
        await provider.exec(handle, "true")
        # One lease, as resume() gives a leased sandbox, not the full lifetime.
        assert ("connect", 1200) in remote.events
        assert provider._leases[handle.sandbox_id].sandbox is handle.raw
        await provider.close(handle)
        assert handle.sandbox_id not in provider._leases
        await provider.aclose()

    async def test_snapshot_resumes_a_parked_sandbox_first(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        assert remote.state == "paused"
        assert await provider.snapshot(handle) == "snap-1"
        assert _kinds(remote) == ["create", "pause", "paused", "connect", "snapshot", "pause", "paused"]
        assert remote.violations == []

    async def test_idle_timeout_defers_the_pause_and_a_new_request_cancels_it(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _idle_provider(idle_s=0.05)
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.exec(handle, "one")
        await asyncio.sleep(0.02)
        await provider.exec(handle, "two")
        assert _kinds(remote) == ["create", "exec", "exec"]
        await asyncio.sleep(0.1)
        assert _kinds(remote) == ["create", "exec", "exec", "pause", "paused"]

    async def test_never_pauses_while_a_request_is_in_flight(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        remote.command_delay = 0.03
        results = await asyncio.gather(*(provider.exec(handle, f"cmd{i}") for i in range(4)))
        await asyncio.sleep(0.01)
        assert [r.return_code for r in results] == [0] * 4
        assert remote.violations == []
        assert remote.state == "paused"

    async def test_request_waits_out_a_pause_already_sent(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider(idle_s=0.01)
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.exec(handle, "one")
        remote.pause_delay = 0.1
        await asyncio.sleep(0.03)  # the idle pause is now with the server
        assert remote.events[-1] == ("pause",)
        result = await provider.exec(handle, "two")
        assert result.return_code == 0
        assert remote.events[-4:] == [("pause",), ("paused",), ("connect", 3600), ("exec", "two")]
        assert remote.violations == []

    async def test_file_transfers_resume_first_and_pause_after(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.write_file(handle, "/tmp/x", b"data")
        assert await provider.read_file(handle, "/tmp/x") == b"data"
        assert _kinds(remote) == [
            "create",
            "pause",
            "paused",
            "connect",
            "write",
            "pause",
            "paused",
            "connect",
            "read",
            "pause",
            "paused",
        ]

    async def test_spec_file_upload_cancels_the_post_create_pause(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider(idle_s=0.05)
        sandbox = AsyncSandbox(provider, _spec(files={"/work/seed.txt": "seed"}))
        await sandbox.start()
        remote = next(iter(gateway.values()))
        assert _kinds(remote) == ["create", "write"]
        await asyncio.sleep(0.1)
        assert remote.state == "paused"
        await sandbox.stop()
        assert remote.state == "killed"

    async def test_failed_pause_forces_a_reconnect_before_the_next_request(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.exec(handle, "one")
        remote.pause_outcomes = [ConnectionError("lost")]
        await provider.exec(handle, "two")
        assert remote.state == "running"  # the pause never reached the server
        result = await provider.exec(handle, "three")
        assert result.return_code == 0
        assert remote.events[-5:] == [("pause",), ("connect", 3600), ("exec", "three"), ("pause",), ("paused",)]

    async def test_refused_pause_leaves_the_sandbox_running(
        self, gateway: dict[str, FakeRemote], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.exec(handle, "one")
        # A 409 the SDK maps to False. AgentENV sends one during a snapshot or fork, when status reads
        # paused although the VM runs again, so status must not count it as paused.
        remote.pause_outcomes = [False]
        get_info = AsyncMock(return_value=types.SimpleNamespace(state="paused"))
        monkeypatch.setattr(RemoteFakeSandbox, "get_info", get_info)
        await provider.exec(handle, "two")
        assert remote.state == "running"
        await provider.exec(handle, "three")
        assert ("connect", 3600) not in remote.events[remote.events.index(("exec", "two")) :]
        get_info.assert_not_awaited()

    async def test_explicit_pause_after_an_idle_pause_succeeds(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        assert remote.state == "paused"
        # The idle timer already paused it: a second pause would get a 409, so none is sent.
        await provider.pause(handle)
        assert _kinds(remote).count("pause") == 1
        assert await provider.status(handle) is SandboxStatus.PAUSED
        assert (await provider.exec(handle, "true")).return_code == 0
        await provider.close(handle)

    async def test_explicit_pause_after_a_failed_idle_pause_pauses_again(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        remote.pause_outcomes = [ConnectionError("lost")]
        await provider.exec(handle, "one")
        await asyncio.sleep(0.01)
        assert remote.state == "running"  # the idle pause never reached the server
        await provider.pause(handle)
        assert remote.state == "paused"
        assert _kinds(remote).count("pause") == 3
        await provider.close(handle)

    async def test_explicit_pause_raises_when_refused(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider(idle_s=60.0)
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        remote.pause_outcomes = [False]
        with pytest.raises(RuntimeError, match="refused pause with 409"):
            await provider.pause(handle)
        assert remote.state == "running"
        assert (await provider.exec(handle, "true")).return_code == 0
        assert not any(event[0] == "connect" for event in remote.events)
        await provider.close(handle)

    @pytest.mark.parametrize(("connection", "expected"), [({}, 90.0), ({"request_timeout_s": 12}, 12)])
    async def test_resume_keeps_the_request_timeout(
        self, gateway: dict[str, FakeRemote], connection: dict[str, object], expected: float
    ) -> None:
        provider = E2BProvider(
            connection=connection,
            create={"template": "base", "idle_policy": "pause", "idle_timeout_s": 0.0},
            exec={"background": False},
        )
        handle = await provider.create(_spec(ready_timeout_s=90))
        remote = gateway[handle.sandbox_id]
        await provider.exec(handle, "one")
        await provider.exec(handle, "two")
        # Each resume keeps the create request timeout, unless connection.request_timeout_s is configured.
        assert [event for event in remote.events if event[0] == "connect"] == [("connect", 3600)] * 2
        assert remote.request_timeout == expected

    async def test_resume_failure_returns_a_sandbox_error_and_the_next_request_retries(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        original = handle.raw
        remote.connect_outcomes = [ConnectionError("gateway down")]
        result = await provider.exec(handle, "one")
        assert (result.return_code, result.error_type) == (125, "sandbox")
        assert "gateway down" in result.stderr
        assert handle.raw is original
        result = await provider.exec(handle, "two")
        assert result.return_code == 0
        assert [e for e in remote.events if e[0] == "connect"] == [("connect", 3600)] * 2

    async def test_explicit_pause_waits_for_requests_in_flight(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider(idle_s=10)
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        remote.command_delay = 0.05
        running = asyncio.create_task(provider.exec(handle, "slow"))
        await asyncio.sleep(0.01)
        await provider.pause(handle)
        assert (await running).return_code == 0
        assert _kinds(remote) == ["create", "exec", "pause", "paused"]
        assert remote.violations == []

    async def test_request_after_explicit_pause_resumes_the_sandbox(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider(idle_s=10)
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.pause(handle)
        assert await provider.status(handle) is SandboxStatus.PAUSED
        assert (await provider.exec(handle, "after")).return_code == 0
        assert _kinds(remote) == ["create", "pause", "paused", "connect", "exec"]
        await provider.resume(handle)  # connecting to a running sandbox only extends its lifetime
        assert remote.state == "running"

    async def test_endpoint_resumes_the_sandbox_and_keeps_it_running(self, gateway: dict[str, FakeRemote]) -> None:
        provider = E2BProvider(
            connection={"port_routing": "hostname"},
            create={"template": "base", "idle_policy": "pause", "idle_timeout_s": 0.0},
            exec={"background": False},
        )
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        assert remote.state == "paused"
        endpoint = await provider.endpoint(handle, 8080)
        assert endpoint.endpoint == f"https://8080-{handle.sandbox_id}.sandbox.test"
        await provider.exec(handle, "true")
        await asyncio.sleep(0.01)
        assert _kinds(remote) == ["create", "pause", "paused", "connect", "exec"]
        assert remote.state == "running"

    async def test_serialized_sandbox_stays_running(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        assert await provider.serialize_handle(handle) == {"sandbox_id": handle.sandbox_id}
        await provider.exec(handle, "true")
        await asyncio.sleep(0.01)
        assert _kinds(remote) == ["create", "pause", "paused", "connect", "exec"]
        assert remote.state == "running"

    async def test_close_cancels_a_pending_pause(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider(idle_s=0.05)
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.exec(handle, "one")
        await provider.close(handle)
        await asyncio.sleep(0.1)
        assert _kinds(remote) == ["create", "exec", "kill"]
        assert handle.raw is None
        assert provider._states == {}

    async def test_close_kills_a_paused_sandbox_without_resuming_it(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider()
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.close(handle)
        assert _kinds(remote) == ["create", "pause", "paused", "kill"]

    async def test_close_waits_out_a_pause_already_sent(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider(idle_s=0.01)
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.exec(handle, "one")
        remote.pause_delay = 0.05
        await asyncio.sleep(0.03)
        await provider.close(handle)
        assert remote.events[-3:] == [("pause",), ("paused",), ("kill",)]

    async def test_aclose_waits_for_pauses_already_sent(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _idle_provider(idle_s=0.01)
        handle = await provider.create(_spec())
        remote = gateway[handle.sandbox_id]
        await provider.exec(handle, "one")
        remote.pause_delay = 0.05
        await asyncio.sleep(0.03)
        await provider.aclose()
        # The pause finishes first; the sandbox is then killed, since a paused one never reaches its TTL.
        assert remote.events[-2:] == [("paused",), ("kill",)]

    async def test_aclose_kills_sandboxes_left_paused_and_leaves_running_ones(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _idle_provider()
        paused = await provider.create(_spec())
        pinned = await provider.create(_spec())
        await provider.serialize_handle(pinned)
        assert (gateway[paused.sandbox_id].state, gateway[pinned.sandbox_id].state) == ("paused", "running")
        await provider.aclose()
        assert gateway[paused.sandbox_id].state == "killed"
        assert gateway[pinned.sandbox_id].state == "running"  # still reclaimed at its TTL

    async def test_aclose_leaves_a_sandbox_inside_its_idle_timeout_running(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _idle_provider(idle_s=60.0)
        handle = await provider.create(_spec())
        await provider.aclose()
        assert gateway[handle.sandbox_id].state == "running"


def test_sync_sandbox_idle_pause_round_trip(gateway: dict[str, FakeRemote]) -> None:
    with Sandbox(_idle_provider(), _spec(files={"/work/seed.txt": "seed"})) as sandbox:
        sandbox.start()
        assert sandbox.status() is SandboxStatus.PAUSED
        assert sandbox.exec("cat /work/seed.txt").return_code == 0
        assert sandbox.exec("true").return_code == 0
        assert sandbox.status() is SandboxStatus.PAUSED
    remote = next(iter(gateway.values()))
    assert remote.state == "killed"
    assert remote.violations == []
    assert _kinds(remote).count("connect") == 3


def _suspend_provider(idle_s: float = 0.0, *, operations: dict | None = None, **create: object) -> E2BProvider:
    return E2BProvider(
        connection={"api_url": "https://gateway.test", "sandbox_url": "https://gateway.test"},
        operations=operations,
        create={"template": "base", "idle_policy": "suspend", "idle_timeout_s": idle_s, **create},
        exec={"background": False},
    )


class TestSuspend:
    async def test_create_suspends_until_the_first_request(
        self, gateway: dict[str, FakeRemote], caplog: pytest.LogCaptureFixture
    ) -> None:
        provider = _suspend_provider()
        with caplog.at_level("DEBUG", logger=e2b_provider.__name__):
            handle = await provider.create(_spec())
        assert handle.sandbox_id == "sbx-1"
        assert gateway["sbx-1"].events == [("create",), ("snapshot",), ("kill",)]
        assert list(RemoteFakeSandbox.snapshots) == ["snap-1"]
        assert await provider.status(handle) is SandboxStatus.PAUSED
        assert any(
            re.search(r"suspended sbx-1 \(idle\) to snapshot snap-1 in", record.message) for record in caplog.records
        )

    async def test_restore_creates_from_the_snapshot_with_the_original_create_args(
        self, gateway: dict[str, FakeRemote], caplog: pytest.LogCaptureFixture
    ) -> None:
        provider = _suspend_provider(secure=False, allow_internet_access=False)
        handle = await provider.create(_spec(ttl_s=18000, env={"FOO": "bar"}, metadata={"run": "demo"}))
        with caplog.at_level("DEBUG", logger=e2b_provider.__name__):
            result = await provider.exec(handle, "one")
        assert result.return_code == 0
        assert gateway["sbx-2"].events[:2] == [("restore", "snap-1"), ("exec", "one")]
        kwargs = RemoteFakeSandbox.create_calls[1]
        assert (kwargs["api_url"], kwargs["sandbox_url"], kwargs["template"]) == (
            "https://gateway.test",
            "https://gateway.test",
            "snap-1",
        )
        assert (kwargs["timeout"], kwargs["envs"], kwargs["metadata"]["run"]) == (18000, {"FOO": "bar"}, "demo")
        assert (kwargs["secure"], kwargs["allow_internet_access"]) == (False, False)
        # Everything else the first create sent comes back too, including attribution metadata and lifecycle:
        # create_from_snapshot builds the restore from the same spec.
        first = RemoteFakeSandbox.create_calls[0]
        assert {key: value for key, value in kwargs.items() if key != "template"} == {
            key: value for key, value in first.items() if key != "template"
        }
        assert kwargs["lifecycle"] == {"on_timeout": "kill", "auto_resume": False}
        assert handle.sandbox_id == "sbx-1" and handle.raw.sandbox_id == "sbx-2"
        assert any(
            re.search(r"restored sbx-1 \(request\) as sbx-2 from snapshot snap-1 in", record.message)
            for record in caplog.records
        )
        await provider.exec(handle, "two")
        assert [remote.state for remote in gateway.values()] == ["killed", "killed", "killed"]

    async def test_restore_resends_network_rules_and_lifecycle(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider(network=_NETWORK, auto_resume=True)
        handle = await provider.create(_spec())
        await provider.exec(handle, "one")
        first, restore = RemoteFakeSandbox.create_calls[:2]
        assert restore["template"] == "snap-1"
        assert restore["network"] == first["network"] == _NETWORK
        assert restore["lifecycle"] == first["lifecycle"] == {"on_timeout": "pause", "auto_resume": True}
        await provider.close(handle)

    async def test_restore_creates_through_post_sandboxes_with_extension_params(
        self, gateway: dict[str, FakeRemote], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = _suspend_provider(custom_extension_params={"queue": "gym"})
        calls: list[dict] = []

        async def create_with_extension_params(e2b, kwargs, extension_params):
            calls.append({**kwargs, "extension_params": extension_params})
            return await RemoteFakeSandbox.create(**kwargs)

        monkeypatch.setattr(provider, "_create_with_extension_params", create_with_extension_params)
        handle = await provider.create(_spec(metadata={"run": "demo"}))
        assert (await provider.exec(handle, "one")).return_code == 0
        # The restore goes the same way as the first create, so customExtensionParams reach the backend again.
        assert [call["template"] for call in calls] == ["base", "snap-1"]
        assert calls[1]["metadata"] == calls[0]["metadata"]
        assert calls[0]["extension_params"] == calls[1]["extension_params"] == {"queue": "gym"}
        await provider.close(handle)

    async def test_a_restored_sandbox_holds_a_lease_under_its_own_id(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider(idle_s=10, renew_ttl_s=1200)
        handle = await provider.create(_spec(ttl_s=18000))
        assert set(provider._leases) == {"sbx-1"}
        await provider.pause(handle)
        # The snapshot holds the sandbox now; nothing renews the one that was killed.
        assert provider._leases == {}
        assert (await provider.exec(handle, "one")).return_code == 0
        assert set(provider._leases) == {"sbx-2"} and provider._leases["sbx-2"].sandbox is handle.raw
        assert RemoteFakeSandbox.create_calls[1]["timeout"] == 1200
        await provider.close(handle)
        assert provider._leases == {} and gateway["sbx-2"].state == "killed"
        await provider.aclose()

    async def test_restore_deletes_the_snapshot_it_used_and_keeps_the_files(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _suspend_provider()
        handle = await provider.create(_spec())
        await provider.write_file(handle, "/tmp/x", b"data")
        assert await provider.read_file(handle, "/tmp/x") == b"data"
        assert RemoteFakeSandbox.deleted_snapshots == ["snap-1", "snap-2"]
        assert list(RemoteFakeSandbox.snapshots) == ["snap-3"]

    async def test_never_suspends_while_a_request_is_in_flight(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider()
        handle = await provider.create(_spec())
        await provider.exec(handle, "warm")
        handle.raw.remote.command_delay = 0.03
        results = await asyncio.gather(*(provider.exec(handle, f"cmd{i}") for i in range(4)))
        assert [r.return_code for r in results] == [0] * 4
        assert all(remote.violations == [] for remote in gateway.values())

    async def test_request_waits_out_a_suspend_already_sent(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider(idle_s=0.01)
        handle = await provider.create(_spec())
        await provider.exec(handle, "one")
        RemoteFakeSandbox.snapshot_delay = 0.1
        await asyncio.sleep(0.03)  # the idle suspend is now with the server
        assert gateway["sbx-1"].events[-1] == ("snapshot",)
        assert (await provider.exec(handle, "two")).return_code == 0
        assert gateway["sbx-1"].events[-2:] == [("snapshot",), ("kill",)]
        assert gateway["sbx-2"].events == [("restore", "snap-1"), ("exec", "two")]

    async def test_failed_snapshot_keeps_the_sandbox(self, gateway: dict[str, FakeRemote]) -> None:
        RemoteFakeSandbox.snapshot_outcomes = [ConnectionError("store down")]
        provider = _suspend_provider()
        handle = await provider.create(_spec())
        assert gateway["sbx-1"].state == "running"
        assert (await provider.exec(handle, "one")).return_code == 0
        assert len(gateway) == 1
        assert ("connect", 3600) in gateway["sbx-1"].events
        assert gateway["sbx-1"].state == "killed"  # the next suspend worked

    async def test_kill_failure_after_snapshot_kills_the_source_after_the_restore(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        RemoteFakeSandbox.kill_outcomes = [ConnectionError("lost")]
        provider = _suspend_provider(idle_s=10, operations={"retries": 0})
        handle = await provider.create(_spec())
        await provider.pause(handle)
        assert await provider.status(handle) is SandboxStatus.PAUSED
        assert gateway["sbx-1"].state == "running"
        assert (await provider.exec(handle, "one")).return_code == 0
        assert gateway["sbx-1"].state == "killed"
        assert handle.raw.sandbox_id == "sbx-2"

    async def test_failed_restore_returns_a_sandbox_error_and_the_next_request_retries(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _suspend_provider()
        handle = await provider.create(_spec())
        RemoteFakeSandbox.create_outcomes = [ConnectionError("no capacity")]
        result = await provider.exec(handle, "one")
        assert (result.return_code, result.error_type) == (125, "sandbox")
        assert "could not be restored" in result.stderr and "no capacity" in result.stderr
        assert await provider.status(handle) is SandboxStatus.PAUSED
        assert "snap-1" in RemoteFakeSandbox.snapshots
        assert (await provider.exec(handle, "two")).return_code == 0
        assert [call["template"] for call in RemoteFakeSandbox.create_calls] == ["base", "snap-1", "snap-1"]

    async def test_explicit_pause_suspends_and_resume_restores(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider(idle_s=10)
        handle = await provider.create(_spec())
        await provider.pause(handle)
        await provider.pause(handle)
        assert list(RemoteFakeSandbox.snapshots) == ["snap-1"]
        await provider.resume(handle)
        assert handle.raw.sandbox_id == "sbx-2"
        await provider.resume(handle)  # running: reconnects, no new sandbox
        assert len(gateway) == 2 and gateway["sbx-2"].events[-1] == ("connect", 3600)
        assert await provider.status(handle) is SandboxStatus.RUNNING

    async def test_close_of_a_suspended_sandbox_deletes_its_snapshot_and_kills_nothing(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _suspend_provider()
        handle = await provider.create(_spec())
        await provider.close(handle)
        assert RemoteFakeSandbox.deleted_snapshots == ["snap-1"]
        assert RemoteFakeSandbox.snapshots == {}
        assert gateway["sbx-1"].events == [("create",), ("snapshot",), ("kill",)]
        assert handle.raw is None and provider._states == {}

    async def test_close_of_a_restored_sandbox_kills_it(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider(idle_s=10)
        handle = await provider.create(_spec())
        await provider.pause(handle)
        await provider.exec(handle, "one")
        await provider.close(handle)
        assert gateway["sbx-2"].state == "killed"
        assert RemoteFakeSandbox.snapshots == {}

    async def test_cancelled_restore_kills_what_it_created(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider()
        handle = await provider.create(_spec())
        RemoteFakeSandbox.create_delay = 0.05
        request = asyncio.create_task(provider.exec(handle, "one"))
        await asyncio.sleep(0.01)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await provider.aclose()  # waits for the reaper
        assert gateway["sbx-2"].state == "killed"
        assert ("exec", "one") not in gateway["sbx-2"].events

    async def test_aclose_deletes_snapshots_of_unclosed_suspended_sandboxes(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _suspend_provider()
        await provider.create(_spec())
        await provider.aclose()
        assert RemoteFakeSandbox.snapshots == {}

    async def test_close_keeps_a_snapshot_it_could_not_delete_for_the_next_close(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _suspend_provider(operations={"retries": 0})
        handle = await provider.create(_spec())
        RemoteFakeSandbox.delete_outcomes = [ConnectionError("store down")]
        with pytest.raises(RuntimeError, match=r"snap-1 .*close\(\) can be retried"):
            await provider.close(handle)
        assert list(RemoteFakeSandbox.snapshots) == ["snap-1"]
        assert handle.sandbox_id in provider._states
        await provider.close(handle)
        assert RemoteFakeSandbox.snapshots == {} and provider._states == {}

    async def test_aclose_deletes_a_snapshot_a_failed_close_left(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider(operations={"retries": 0})
        handle = await provider.create(_spec())
        RemoteFakeSandbox.delete_outcomes = [ConnectionError("store down")]
        with pytest.raises(RuntimeError, match="can be retried"):
            await provider.close(handle)
        await provider.aclose()
        assert RemoteFakeSandbox.snapshots == {}

    async def test_restore_retries_a_snapshot_delete_that_failed(self, gateway: dict[str, FakeRemote]) -> None:
        provider = _suspend_provider(operations={"retries": 0})
        handle = await provider.create(_spec())
        state = provider._states[handle.sandbox_id]
        RemoteFakeSandbox.delete_outcomes = [ConnectionError("store down")]
        # The request itself succeeds; only the cleanup of the snapshot it restored from failed.
        assert (await provider.exec(handle, "one")).return_code == 0
        await asyncio.sleep(0.01)
        assert state.stale_snapshots == ["snap-1"]
        assert sorted(RemoteFakeSandbox.snapshots) == ["snap-1", "snap-2"]
        assert (await provider.exec(handle, "two")).return_code == 0
        await asyncio.sleep(0.01)
        assert state.stale_snapshots == []
        assert sorted(RemoteFakeSandbox.snapshots) == ["snap-3"]
        await provider.close(handle)
        assert RemoteFakeSandbox.snapshots == {}

    @pytest.mark.parametrize("cleanup", ["close", "aclose"])
    async def test_close_and_aclose_delete_snapshots_a_restore_could_not(
        self, gateway: dict[str, FakeRemote], cleanup: str
    ) -> None:
        provider = _suspend_provider(operations={"retries": 0})
        handle = await provider.create(_spec())
        RemoteFakeSandbox.delete_outcomes = [ConnectionError("store down")]
        await provider.exec(handle, "one")
        await asyncio.sleep(0.01)
        assert sorted(RemoteFakeSandbox.snapshots) == ["snap-1", "snap-2"]
        await (provider.close(handle) if cleanup == "close" else provider.aclose())
        assert RemoteFakeSandbox.snapshots == {}

    async def test_serialize_restores_the_sandbox_and_names_the_one_now_running(
        self, gateway: dict[str, FakeRemote]
    ) -> None:
        provider = _suspend_provider()
        handle = await provider.create(_spec())
        assert await provider.serialize_handle(handle) == {"sandbox_id": "sbx-2"}
        await provider.exec(handle, "one")
        await asyncio.sleep(0.01)
        assert gateway["sbx-2"].state == "running"
        assert gateway["sbx-2"].events == [("restore", "snap-1"), ("exec", "one")]


def test_sync_sandbox_suspend_round_trip(gateway: dict[str, FakeRemote]) -> None:
    with Sandbox(_suspend_provider(), _spec(files={"/work/seed.txt": "seed"})) as sandbox:
        sandbox.start()
        assert sandbox.status() is SandboxStatus.PAUSED
        assert sandbox.exec("cat /work/seed.txt").return_code == 0
    assert all(remote.state == "killed" for remote in gateway.values())
    assert RemoteFakeSandbox.snapshots == {}
