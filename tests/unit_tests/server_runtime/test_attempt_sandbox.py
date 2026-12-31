# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attempt sandbox: what the Resources Server declares at seed, and how the base Environment Server plans,
starts, lends and stops each attempt's sandbox group."""

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
from fastapi import Body
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.core.episode_types import BaseEpisodeRequest, BaseEpisodeResponse, EpisodeId, MaterializedTask, TaskId
from nemo_gym.core.failure_kinds import PROVIDER_CREATE_UNRECORDED, PROVIDER_REQUEST_REJECTED, PROVIDER_SETUP_FAILED
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.failures import sandbox_failure
from nemo_gym.sandbox.providers.base import (
    SandboxCapabilities,
    SandboxCreateError,
    SandboxExecResult,
    SandboxHandle,
    SandboxSidecarSpec,
    SandboxSpec,
    SandboxStatus,
)
from nemo_gym.server_runtime.attempt_sandbox import (
    PREPARE_SANDBOX_PATH,
    AttemptSandboxConfig,
    ResourcesPrepareSandboxRequest,
    SandboxGroupSidecar,
    SandboxGroupSpec,
    VerifierMode,
)
from nemo_gym.server_runtime.base_environment_server import (
    ATTEMPT_SANDBOX_BLOCKS,
    AttemptSandboxEnvironmentServerConfig,
    BaseEnvironmentServer,
    BaseEnvironmentServerConfig,
    CleanupContext,
)
from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    SimpleResourcesServer,
)
from nemo_gym.server_runtime.owned_sandboxes import OwnedSandboxes


SEED = {
    "resources_session_id": "resources-session",
    "episode_id": {"rollout_id": "rollout", "attempt": 0},
    "task_id": {"taskset": "tasks", "task_id": "task"},
    "task_data": {"question": "2+2"},
}
ACCESS = {
    "connection": {"kind": "direct", "provider_config_ref": "attempt_sandboxes", "descriptor": {"sandbox_id": "sb"}},
    "workdir": "/workspace",
}
PREPARE = {
    "resources_session_id": "resources-session",
    "episode_id": SEED["episode_id"],
    "task_id": SEED["task_id"],
    "task_data": SEED["task_data"],
    "sandbox_access": ACCESS,
}


# --- What the Resources Server declares at seed ---------------------------------------------------------------------


class _Verifier(SimpleResourcesServer):
    async def verify(self, body: Any) -> Any:
        raise NotImplementedError


class _CodeVerifier(_Verifier):
    verifier_mode = "separate"

    def sandbox_group(self, body: ResourcesSeedSessionRequest) -> SandboxGroupSpec | None:
        return SandboxGroupSpec(image="python:3.13-slim", files={"tests/test_task.py": body.task_data["question"]})


class _Preparer(_Verifier):
    prepared: ClassVar[list[ResourcesPrepareSandboxRequest]] = []

    async def prepare_sandbox(self, body: ResourcesPrepareSandboxRequest) -> None:
        self.prepared.append(body)


def _resources(cls: type[SimpleResourcesServer]) -> TestClient:
    config = BaseResourcesServerConfig(host="", port=0, entrypoint="", name="resources")
    return TestClient(cls(config=config, server_client=MagicMock(spec=ServerClient)).setup_webserver())


def test_a_resources_server_that_declares_nothing_keeps_the_seed_reply_and_serves_no_prepare() -> None:
    client = _resources(_Verifier)

    reply = client.post("/seed_session", json=SEED)

    # The reply keeps its wire shape: no sandbox keys, so an older Environment Server still validates it.
    assert reply.json() == {
        "resources_session_id": "resources-session",
        "resources_tools": None,
        "sandbox_access": None,
    }
    assert client.post(PREPARE_SANDBOX_PATH, json=PREPARE).status_code == 404


def test_a_server_declares_the_group_its_hook_describes_and_where_its_verifier_runs() -> None:
    reply = _resources(_CodeVerifier).post("/seed_session", json=SEED).json()

    group = SandboxGroupSpec.model_validate(reply["sandbox_group"])
    assert (group.image, group.files, group.prepare) == ("python:3.13-slim", {"tests/test_task.py": "2+2"}, False)
    assert reply["verifier_mode"] == "separate"
    assert ResourcesSeedSessionResponse.model_validate(reply).verifier_mode == "separate"


def test_an_undeclared_verifier_mode_is_none_and_stays_off_the_wire() -> None:
    reply = ResourcesSeedSessionResponse(resources_session_id="s")

    assert reply.verifier_mode == "none"
    assert "verifier_mode" not in reply.model_dump(mode="json")
    with pytest.raises(ValidationError):
        ResourcesSeedSessionResponse(resources_session_id="s", verifier_mode="mixed")


class _OwnReply(_Verifier):
    """Overrides seed_session and builds its reply without sandbox_declaration."""

    verifier_mode = "separate"

    async def seed_session(self, body: ResourcesSeedSessionRequest) -> ResourcesSeedSessionResponse:
        return ResourcesSeedSessionResponse(resources_session_id=body.resources_session_id)


class _OwnDictReply(_Verifier):
    verifier_mode = "separate"

    async def seed_session(self, body: ResourcesSeedSessionRequest) -> dict[str, Any]:
        return {"resources_session_id": body.resources_session_id}


class _OwnReplyWithMode(_Verifier):
    verifier_mode = "separate"

    async def seed_session(self, body: ResourcesSeedSessionRequest) -> ResourcesSeedSessionResponse:
        return ResourcesSeedSessionResponse(resources_session_id=body.resources_session_id, verifier_mode="shared")


class _OwnReplyNoMode(_Verifier):
    async def seed_session(self, body: ResourcesSeedSessionRequest) -> ResourcesSeedSessionResponse:
        return ResourcesSeedSessionResponse(resources_session_id=body.resources_session_id)


@pytest.mark.parametrize("cls", [_OwnReply, _OwnDictReply])
def test_an_overridden_seed_that_drops_the_declaration_still_sends_the_class_verifier_mode(
    cls: type[SimpleResourcesServer],
) -> None:
    reply = _resources(cls).post("/seed_session", json=SEED)

    assert reply.status_code == 200
    # Without it, the Environment Server would read "none" and run a separate verifier with no sandbox.
    assert ResourcesSeedSessionResponse.model_validate(reply.json()).verifier_mode == "separate"


def test_an_overridden_seed_keeps_a_mode_its_reply_sets_and_a_server_without_one_sends_none() -> None:
    explicit = _resources(_OwnReplyWithMode).post("/seed_session", json=SEED).json()
    undeclared = _resources(_OwnReplyNoMode).post("/seed_session", json=SEED).json()

    assert explicit["verifier_mode"] == "shared"
    assert "verifier_mode" not in undeclared


@pytest.mark.parametrize("dump_reply", [False, True], ids=["typed", "dict"])
def test_seed_preserves_an_explicit_none_over_the_class_verifier_mode(dump_reply: bool) -> None:
    class ExplicitNone(_CodeVerifier):
        async def seed_session(
            self, body: ResourcesSeedSessionRequest
        ) -> ResourcesSeedSessionResponse | dict[str, Any]:
            reply = ResourcesSeedSessionResponse(resources_session_id=body.resources_session_id, verifier_mode="none")
            return reply.model_dump(mode="json") if dump_reply else reply

    response = _resources(ExplicitNone).post("/seed_session", json=SEED)

    assert response.status_code == 200
    assert response.json()["verifier_mode"] == "none"


def test_resources_can_declare_a_grader_image_without_replacing_the_agent_group() -> None:
    class MathVerifier(_CodeVerifier):
        def verifier_group(self, body: ResourcesSeedSessionRequest) -> SandboxGroupSpec:
            return SandboxGroupSpec(image="math:1", workdir="/grade")

    reply = _resources(MathVerifier).post("/seed_session", json=SEED)
    assert reply.status_code == 200
    seed = ResourcesSeedSessionResponse.model_validate(reply.json())
    assert seed.sandbox_group.image == "python:3.13-slim"
    assert (seed.verifier_group.image, seed.verifier_group.workdir) == ("math:1", "/grade")


def test_a_server_that_prepares_the_group_declares_it_and_serves_the_prepare_route() -> None:
    _Preparer.prepared.clear()
    client = _resources(_Preparer)

    seed = client.post("/seed_session", json=SEED).json()
    prepared = client.post(PREPARE_SANDBOX_PATH, json=PREPARE)

    # Only prepare is declared; the group itself comes from the Environment Server's sandbox_config.
    assert seed["sandbox_group"] == SandboxGroupSpec(prepare=True).model_dump(mode="json")
    assert prepared.status_code == 200
    assert prepared.json() == {"resources_session_id": "resources-session"}
    # It knows the task it prepares without session state of its own.
    assert [(body.task_data, body.sandbox_access.workdir) for body in _Preparer.prepared] == [
        ({"question": "2+2"}, "/workspace")
    ]


def test_a_seed_reply_lends_a_sandbox_or_declares_one_but_not_both() -> None:
    with pytest.raises(ValidationError, match="not both"):
        ResourcesSeedSessionResponse(
            resources_session_id="s",
            sandbox_access=SandboxAccess.model_validate(ACCESS),
            sandbox_group=SandboxGroupSpec(),
        )


def test_a_group_refuses_two_sidecars_of_one_name_and_starts_each_from_its_own_spec() -> None:
    sidecar = SandboxGroupSidecar(name="weather", image="weather:1", env={"PORT": "8080"}, resources={"cpu": 1})

    with pytest.raises(ValidationError, match="unique"):
        SandboxGroupSpec(sidecars=[sidecar, sidecar])
    with pytest.raises(ValidationError):
        SandboxGroupSidecar(name="weather", image="weather:1", resources={"gpus": 1})
    assert sidecar.spec() == SandboxSidecarSpec(
        name="weather", image="weather:1", env={"PORT": "8080"}, resources={"cpu": 1}
    )


# --- The base Environment Server's lifecycle -------------------------------------------------------------------------


class _Provider:
    """A provider that lends sandboxes to other processes and applies the restricted network rules."""

    name = "fake"
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "no_network", "model_only", "hosts_only"}))

    def __init__(self) -> None:
        self.boxes: dict[str, dict[str, Any]] = {}
        self.fail_create: Exception | None = None
        self.commands: list[tuple[str, str | None]] = []
        self.exec_result = SandboxExecResult(stdout="", stderr=None, return_code=0)

    def network_options(self, rule: str, hosts: Sequence[str], provider_options: Mapping[str, Any]) -> dict[str, Any]:
        return {**provider_options, "network_policy": {"rule": rule, "allow": list(hosts)}}

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        if self.fail_create is not None:
            raise self.fail_create
        sandbox_id = f"sb-{len(self.boxes) + 1}"
        self.boxes[sandbox_id] = {"spec": spec, "state": "running"}
        return SandboxHandle(sandbox_id=sandbox_id, provider_name=self.name, raw=None)

    async def exec(self, handle: SandboxHandle, command: str, **kwargs: Any) -> SandboxExecResult:
        self.commands.append((command, kwargs.get("cwd")))
        return self.exec_result

    async def upload_file(self, handle: SandboxHandle, source_path: Any, target_path: str) -> None:
        pass

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Any) -> None:
        pass

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.RUNNING if self.boxes[handle.sandbox_id]["state"] == "running" else SandboxStatus.STOPPED

    async def close(self, handle: SandboxHandle) -> None:
        self.boxes[handle.sandbox_id]["state"] = "stopped"

    async def aclose(self) -> None:
        pass

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        return {"sandbox_id": handle.sandbox_id, "scope": scope}

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        return SandboxHandle(sandbox_id=str(descriptor["sandbox_id"]), provider_name=self.name, raw=None)

    def running(self) -> list[str]:
        return [sandbox_id for sandbox_id, box in self.boxes.items() if box["state"] == "running"]


class _OpenProvider(_Provider):
    """A provider that applies no restricted network rule."""

    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit"}))


class _SidecarProvider(_Provider):
    """A provider that also starts the sidecars a spec declares."""

    async def sidecar_exec(
        self, handle: SandboxHandle, sidecar: str, argv: list[str], **kwargs: Any
    ) -> SandboxExecResult:
        return SandboxExecResult(stdout="", stderr=None, return_code=0)

    async def download_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: str, target_path: Path
    ) -> None:
        pass

    async def upload_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: Path, target_path: str
    ) -> None:
        pass

    def sidecar_host(self, handle: SandboxHandle, sidecar: str) -> str:
        return sidecar


class _TaskInput(BaseModel):
    value: str = "task"


class _Request(BaseEpisodeRequest[_TaskInput]):
    pass


class _Response(BaseEpisodeResponse[str]):
    pass


class _Server(BaseEnvironmentServer[_Request, _Response]):
    """An Environment Server type other than single_agent_turn: its agent turn is a wait while it holds the group."""

    request_model = _Request
    response_model = _Response
    lends_sandboxes = True
    owned_sandbox_blocks = ATTEMPT_SANDBOX_BLOCKS
    turn: ClassVar[asyncio.Event | None] = None

    async def run(self, request: _Request, cleanup: CleanupContext) -> _Response:
        key = f"attempt/{request.episode_id.capture_key}"
        cleanup.register_cleanup("attempt sandbox", lambda: self.stop_attempt_sandbox(key))
        attempt, access = await self.seed_attempt_sandbox(request, key=key, verifier_mode="shared")
        if self.turn is not None:
            await self.turn.wait()
        lent = await self.verifier_sandbox_access(request, attempt)
        await self.release_attempt_sandbox(key)
        return _Response(
            episode_id=request.episode_id,
            task_id=request.task.task_id,
            result=f"{access.connection.descriptor['sandbox_id']} {lent.connection.descriptor['sandbox_id']}",
        )

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        return AggregateMetrics()


class _ToolGrantingServer(_Server):
    """A server whose protocol grants the agent the tools a sidecar serves."""

    grants_tool_sidecars = True


SANDBOX_CONFIG = {
    "image": "python:3.13-slim",
    "workdir": "/workspace",
    "env": {"FROM_CONFIG": "1", "SHARED": "config"},
    "ttl_s": 3600,
    "network": "inherit",
}


def _server(
    provider: _Provider | None = None,
    *,
    configured: bool = True,
    server_type: type[_Server] = _Server,
    **config: Any,
) -> _Server:
    settings = AttemptSandboxEnvironmentServerConfig.model_validate(
        {"name": "environment", "host": "", "port": 0, "entrypoint": "", "cleanup_timeout_seconds": 10}
        | ({"sandbox_provider": "attempt_sandboxes", "sandbox_config": SANDBOX_CONFIG} if configured else {})
        | config
    )
    server = server_type(config=settings, server_client=MagicMock(spec=ServerClient))
    if provider is not None:
        server._owned_sandboxes["sandbox_provider"] = OwnedSandboxes(
            provider,
            state_dir=None,
            server_name="environment",
            provider_config_ref="attempt_sandboxes",
            global_config={},
        )
    return server


def _request() -> _Request:
    return _Request(
        episode_id=EpisodeId(rollout_id="rollout", attempt=1),
        task=MaterializedTask(task_id=TaskId(taskset="tasks", task_id="task"), task_input=_TaskInput()),
    )


def _refusal(error: pytest.ExceptionInfo[NgFailureEvent]) -> tuple[str, bool]:
    return error.value.stage, error.value.episode_terminal


@pytest.mark.parametrize("verifier_mode", ["none", "shared", "separate"])
async def test_a_configured_server_lends_the_agent_a_group_at_seed_for_every_verifier_mode(
    verifier_mode: VerifierMode,
) -> None:
    provider = _Provider()
    server = _server(provider)

    attempt, access = await server.seed_attempt_sandbox(_request(), key="attempt/a", verifier_mode=verifier_mode)

    assert (attempt.key, attempt.verifier_mode) == ("attempt/a", verifier_mode)
    assert (attempt.image, access.workdir) == ("python:3.13-slim", "/workspace")
    assert provider.running() == [access.connection.descriptor["sandbox_id"]]
    await server.stop_attempt_sandbox(attempt.key)
    assert provider.running() == []


def test_without_a_sandbox_provider_the_agent_runs_where_it_ran_before() -> None:
    server = _server(configured=False)

    assert server.plan_attempt_sandbox(key="a") is None
    assert server.plan_attempt_sandbox(key="a", lent=SandboxAccess.model_validate(ACCESS)) is None


@pytest.mark.parametrize(
    "plan, reason",
    [
        (
            {"configured": False, "group": SandboxGroupSpec(image="verifier:1")},
            "'resources' declares a sandbox group at seed, but environment sets no sandbox_provider",
        ),
        (
            {"configured": False, "verifier_mode": "separate"},
            "'resources' declares verifier_mode 'separate' at seed, but environment sets no sandbox_provider",
        ),
        (
            {"configured": False, "lent": SandboxAccess.model_validate(ACCESS), "verifier_mode": "separate"},
            "'resources' declares verifier_mode 'separate' at seed, but environment sets no sandbox_provider",
        ),
        (
            {"configured": False, "verifier_mode": "shared"},
            "'resources' declares verifier_mode 'shared' at seed, but environment sets no sandbox_provider",
        ),
        (
            {"provider": _OpenProvider(), "verifier_mode": "separate"},
            "declares verifier_mode 'separate', whose group starts with no_network, but sandbox provider",
        ),
        (
            {"lent": SandboxAccess.model_validate(ACCESS)},
            "a Resources Server only borrows the sandbox the Environment Server lends",
        ),
        (
            {"sandbox_config": SANDBOX_CONFIG | {"image": None}},
            "the attempt's sandbox group has no image",
        ),
        (
            {"group": SandboxGroupSpec(sidecars=[SandboxGroupSidecar(name="db", image="db")])},
            "declares sidecars, which provider _Provider of 'attempt_sandboxes' cannot start",
        ),
        (
            {
                "provider": _SidecarProvider(),
                "group": SandboxGroupSpec(sidecars=[SandboxGroupSidecar(name="tools", image="t", tools_port=8080)]),
            },
            "sidecars ['tools'] serve tools on a tools_port, but _Server does not grant a sidecar's tools",
        ),
        (
            {
                "provider": type("_OpenSidecarProvider", (_SidecarProvider, _OpenProvider), {})(),
                "group": SandboxGroupSpec(
                    sidecars=[SandboxGroupSidecar(name="api", image="api", egress_hosts=["a.b"])]
                ),
            },
            "sidecar 'api' reaches only its own hosts, but sandbox provider",
        ),
    ],
)
def test_a_group_no_attempt_can_have_fails_the_attempt_at_seed_for_good(plan: dict[str, Any], reason: str) -> None:
    provider = plan.pop("provider", _Provider())
    config = {"sandbox_config": plan.pop("sandbox_config")} if "sandbox_config" in plan else {}
    server = _server(provider, configured=plan.pop("configured", True), **config)

    with pytest.raises(NgFailureEvent) as error:
        server.plan_attempt_sandbox(key="a", resources_server="'resources'", **plan)

    assert reason in error.value.failure_reason
    assert _refusal(error) == ("seed", True)
    assert provider.boxes == {}


async def test_the_group_starts_from_the_config_with_the_declared_group_over_it_and_stops_on_every_repeat() -> None:
    provider = _SidecarProvider()
    server = _server(provider, server_type=_ToolGrantingServer)
    group = SandboxGroupSpec(
        image="task:1",
        workdir="/task",
        env={"SHARED": "group"},
        files={"task.txt": "2+2"},
        sidecars=[
            SandboxGroupSidecar(
                name="weather", image="weather:1", egress_hosts=["api.weather.example"], tools_port=8080
            ),
            SandboxGroupSidecar(name="db", image="db:1"),
        ],
    )
    prepared: list[SandboxAccess] = []

    async def prepare(access: SandboxAccess) -> None:
        prepared.append(access)

    attempt, access = await server.seed_attempt_sandbox(
        _request(), key="attempt/a", group=group, verifier_mode="shared", prepare=prepare
    )

    spec = provider.boxes["sb-1"]["spec"]
    assert (spec.image, spec.workdir, spec.ttl_s) == ("task:1", "/task", 3600)
    assert spec.env == {"FROM_CONFIG": "1", "SHARED": "group"}
    assert spec.files == {"task.txt": "2+2"}
    # Each sidecar starts with its own rule, never the main container's: the weather API only, or nothing. The
    # tools port is the one port of a sidecar the main container may reach.
    assert spec.sidecars == (
        SandboxSidecarSpec(
            name="weather",
            image="weather:1",
            provider_options={"network_policy": {"rule": "hosts_only", "allow": ["api.weather.example"]}},
            ports=(8080,),
        ),
        SandboxSidecarSpec(
            name="db", image="db:1", provider_options={"network_policy": {"rule": "no_network", "allow": []}}
        ),
    )
    assert (spec.metadata["task_id"], spec.metadata["rollout_id"]) == ("task", "rollout-a1")
    # Lent with operate scope, through the provider block a borrower resolves, with the declared sidecars, so the
    # borrower reaches each one with sidecar(name); prepare was not declared.
    descriptor = {
        "sandbox_id": "sb-1",
        "scope": "operate",
        "workdir": "/task",
        "sidecars": [
            {"name": "weather", "image": "weather:1", "ports": [8080]},
            {"name": "db", "image": "db:1", "ports": []},
        ],
    }
    assert access.connection.provider_config_ref == "attempt_sandboxes"
    assert access.connection.descriptor == descriptor
    assert access.workdir == "/task"
    assert prepared == []
    # A shared verifier is lent the same group after the agent.
    assert (await server.verifier_sandbox_access(_request(), attempt)).connection.descriptor == descriptor

    await server.release_attempt_sandbox(attempt.key)
    await server.stop_attempt_sandbox(attempt.key)
    assert provider.running() == []


async def test_a_separate_verifier_gets_no_egress_even_when_the_agent_was_allowed_hosts() -> None:
    provider = _Provider()
    server = _server(
        provider, sandbox_config=SANDBOX_CONFIG | {"network": "hosts_only", "allowed_hosts": ["model.example"]}
    )
    attempt, access = await server.seed_attempt_sandbox(_request(), key="a", verifier_mode="separate")

    agent_id = access.connection.descriptor["sandbox_id"]
    assert provider.running() == [agent_id]
    assert provider.boxes[agent_id]["spec"].provider_options["network_policy"] == {
        "rule": "hosts_only",
        "allow": ["model.example"],
    }

    lent = await server.verifier_sandbox_access(_request(), attempt)

    verifier_id = lent.connection.descriptor["sandbox_id"]
    assert verifier_id != agent_id
    assert provider.running() == [verifier_id]
    assert server.sandboxes.keys == ["a/verifier"]
    verifier_policy = provider.boxes[verifier_id]["spec"].provider_options["network_policy"]
    assert verifier_policy == {"rule": "no_network", "allow": []}
    await server.release_attempt_sandbox(attempt.key)
    assert provider.running() == []


async def test_a_separate_verifier_after_an_agent_group_gets_a_fresh_group_once_the_agents_has_stopped() -> None:
    provider = _SidecarProvider()
    server = _server(provider, server_type=_ToolGrantingServer)
    group = SandboxGroupSpec(prepare=True, sidecars=[SandboxGroupSidecar(name="tools", image="t", tools_port=8080)])
    prepared: list[list[str]] = []

    async def prepare(access: SandboxAccess) -> None:
        prepared.append(provider.running())

    attempt, access = await server.seed_attempt_sandbox(
        _request(), key="a", group=group, verifier_mode="separate", prepare=prepare
    )
    assert prepared == [["sb-1"]]
    lent = await server.verifier_sandbox_access(_request(), attempt)

    assert (access.connection.descriptor["sandbox_id"], lent.connection.descriptor["sandbox_id"]) == ("sb-1", "sb-2")
    # The agent's group stopped before the verifier's started, so the verifier gets the response, not its files.
    assert provider.running() == ["sb-2"]
    verifier_spec = provider.boxes["sb-2"]["spec"]
    assert verifier_spec.sidecars == ()
    assert verifier_spec.provider_options["network_policy"] == {"rule": "no_network", "allow": []}
    # The task was prepared once, in the agent's group.
    assert prepared == [["sb-1"]]
    await server.stop_attempt_sandbox(attempt.key)
    assert provider.running() == []


class _StuckProvider(_Provider):
    """A provider whose close of ``stuck`` keeps failing."""

    stuck = "sb-1"

    async def close(self, handle: SandboxHandle) -> None:
        if handle.sandbox_id == self.stuck:
            raise RuntimeError("provider close failed")
        await super().close(handle)


async def test_a_separate_verifier_waits_for_a_confirmed_agent_group_stop() -> None:
    provider = _StuckProvider()
    server = _server(provider)
    attempt, _ = await server.seed_attempt_sandbox(_request(), key="a", verifier_mode="separate")

    with pytest.raises(NgFailureEvent) as error:
        await server.verifier_sandbox_access(_request(), attempt, partial_response="kept")

    assert _refusal(error) == ("verification", False)
    assert "provider close failed" in error.value.failure_reason
    assert error.value.episode_evidence == {"partial_response": "kept"}
    assert list(provider.boxes) == provider.running() == ["sb-1"]

    provider.stuck = ""
    await server.stop_attempt_sandbox(attempt.key)
    assert provider.running() == []


async def test_a_verifier_that_runs_in_the_resources_server_is_lent_nothing_and_the_agents_group_stops_first() -> None:
    provider = _Provider()
    server = _server(provider)

    attempt, access = await server.seed_attempt_sandbox(_request(), key="a")

    assert (attempt.verifier_mode, access.connection.descriptor["sandbox_id"]) == ("none", "sb-1")
    assert await server.verifier_sandbox_access(_request(), attempt) is None
    assert provider.running() == []


async def test_the_working_directory_is_created_before_anyone_borrows_the_group() -> None:
    provider = _Provider()
    server = _server(provider)

    await server.seed_attempt_sandbox(_request(), key="a", group=SandboxGroupSpec(workdir="/task dir"))

    # From the root, since a provider that does not create it cannot run a command in it either.
    assert provider.commands == [("mkdir -p '/task dir'", "/")]


@pytest.mark.parametrize("cause", [ValueError("invalid network option"), ImportError("missing provider dependency")])
async def test_invalid_verifier_spec_is_terminal_and_retains_the_agent_turn(cause: Exception, monkeypatch) -> None:
    provider = _Provider()
    server = _server(provider)
    attempt, _ = await server.seed_attempt_sandbox(_request(), key="a", verifier_mode="separate")

    def invalid_spec(*args, **kwargs):
        raise cause

    monkeypatch.setattr(server.sandboxes, "spec", invalid_spec)
    with pytest.raises(NgFailureEvent) as error:
        await server.verifier_sandbox_access(_request(), attempt, partial_response="kept")

    assert _refusal(error) == ("verification", True)
    assert error.value.__cause__ is cause
    assert error.value.episode_evidence == {"partial_response": "kept"}
    assert not provider.running()


async def test_a_working_directory_that_cannot_be_created_fails_the_attempt_for_a_retry() -> None:
    provider = _Provider()
    provider.exec_result = SandboxExecResult(stdout="", stderr="read-only file system", return_code=1)
    server = _server(provider)

    with pytest.raises(NgFailureEvent) as error:
        await server.seed_attempt_sandbox(_request(), key="a")

    assert _refusal(error) == ("seed", False)
    assert "'/workspace' could not be created (return code 1, no error type): read-only file system" in (
        error.value.failure_reason
    )
    # The started group is the episode's cleanup's to stop.
    await server.stop_attempt_sandbox("a")
    assert provider.running() == []


async def test_a_declared_prepare_runs_once_the_group_has_started() -> None:
    provider = _Provider()
    server = _server(provider)
    seen: list[list[str]] = []

    async def prepare(access: SandboxAccess) -> None:
        seen.append(provider.running())

    await server.seed_attempt_sandbox(_request(), key="a", group=SandboxGroupSpec(prepare=True), prepare=prepare)

    assert seen == [["sb-1"]]


async def test_a_sandbox_request_the_provider_refuses_as_invalid_ends_the_episode() -> None:
    provider = _Provider()
    server = _server(provider)
    provider.fail_create = ValueError("provider_options.allowed_domains has an empty host")

    with pytest.raises(NgFailureEvent) as error:
        await server.seed_attempt_sandbox(_request(), key="a")

    # Every attempt would send the same request, so it is not retried.
    assert _refusal(error) == ("seed", True)
    assert error.value.failure_kind == PROVIDER_SETUP_FAILED
    assert provider.running() == []


async def test_a_separate_group_that_cannot_start_fails_the_attempt_for_a_retry_and_leaves_nothing_running() -> None:
    provider = _Provider()
    server = _server(provider)
    attempt, access = await server.seed_attempt_sandbox(_request(), key="a", verifier_mode="separate")
    assert provider.running() == [access.connection.descriptor["sandbox_id"]]
    provider.fail_create = SandboxCreateError("provider unreachable")

    with pytest.raises(NgFailureEvent) as error:
        await server.verifier_sandbox_access(_request(), attempt, partial_response="kept")

    # An infrastructure failure: retried, never scored, and the evidence of the turn is kept.
    assert _refusal(error) == ("verification", False)
    assert error.value.failure_kind == PROVIDER_SETUP_FAILED
    assert "SandboxCreateError: provider unreachable" in error.value.failure_reason
    assert error.value.episode_evidence == {"partial_response": "kept"}
    assert provider.running() == []
    assert server.sandboxes.keys == []


async def test_a_provider_that_refuses_the_sandbox_request_fails_the_attempt_for_good() -> None:
    provider = _Provider()
    provider.fail_create = sandbox_failure(
        operation="create",
        failure_kind=PROVIDER_REQUEST_REJECTED,
        provider=provider.name,
        reason="the sandbox has no egress allow list",
    )
    server = _server(provider)

    with pytest.raises(NgFailureEvent) as error:
        await server.seed_attempt_sandbox(_request(), key="a", verifier_mode="shared")

    # The same request is refused again, so the attempt is not retried.
    assert _refusal(error) == ("seed", True)
    assert error.value.failure_kind == PROVIDER_REQUEST_REJECTED
    assert "no egress allow list" in error.value.failure_reason
    assert provider.running() == []


@pytest.mark.parametrize(
    ("kind", "terminal"),
    [(PROVIDER_REQUEST_REJECTED, True), (PROVIDER_CREATE_UNRECORDED, False), (None, False)],
)
async def test_a_reusable_verifier_that_cannot_start_keeps_the_providers_failure_kind(kind, terminal) -> None:
    provider = _Provider()
    server = _server(provider)
    group = SandboxGroupSpec(image="python:3.13-slim", workdir="/workspace", max_verifier_uses=16)
    attempt, _ = await server.seed_attempt_sandbox(_request(), key="a", verifier_mode="separate", verifier_group=group)
    provider.fail_create = (
        SandboxCreateError("provider unreachable")
        if kind is None
        else sandbox_failure(operation="create", failure_kind=kind, provider=provider.name, reason="refused")
    )

    with pytest.raises(NgFailureEvent) as error:
        async with server.verifier_checkout(_request(), attempt, partial_response="kept"):
            pytest.fail("a verifier that cannot start is never lent")

    # As start_attempt_sandbox does: a refusal is final, and the provider's kind reaches the outcome policy.
    assert _refusal(error) == ("verification", terminal)
    assert error.value.failure_kind == (kind or PROVIDER_SETUP_FAILED)
    assert error.value.episode_evidence == {"partial_response": "kept"}
    assert provider.running() == []


@pytest.mark.parametrize("max_uses", [1, 16], ids=["fresh", "reused"])
async def test_a_verifier_cap_makes_concurrent_grades_wait_for_a_live_verifier(max_uses: int) -> None:
    class _Counting(_Provider):
        peak = 0

        async def create(self, spec: SandboxSpec) -> SandboxHandle:
            handle = await super().create(spec)
            self.peak = max(self.peak, len(self.running()))
            return handle

    provider = _Counting()
    server = _server(provider)
    group = SandboxGroupSpec(
        image="python:3.13-slim", workdir="/workspace", max_verifier_uses=max_uses, max_concurrent_verifiers=1
    )
    attempt, _ = await server.seed_attempt_sandbox(_request(), key="a", verifier_mode="separate", verifier_group=group)

    async def grade() -> None:
        async with server.verifier_checkout(_request(), attempt) as (_, use):
            for _ in range(20):
                await asyncio.sleep(0)
            use.reusable = True

    await asyncio.wait_for(asyncio.gather(grade(), grade()), 5)

    # One verifier at a time: a reused one serves both grades, a fresh one is stopped before the next starts.
    assert provider.peak == 1
    assert len(provider.boxes) == (2 if max_uses > 1 else 3)  # The agent's group, then the verifiers.


async def test_a_failed_prepare_is_retried_only_when_the_resources_servers_error_is() -> None:
    provider = _Provider()
    server = _server(provider)

    async def prepare(access: SandboxAccess) -> None:
        raise TimeoutError("resources server did not answer")

    with pytest.raises(NgFailureEvent) as error:
        await server.seed_attempt_sandbox(_request(), key="a", group=SandboxGroupSpec(prepare=True), prepare=prepare)

    assert _refusal(error) == ("seed", False)
    # The started group is the episode's cleanup's to stop.
    assert provider.running() == ["sb-1"]
    await server.stop_attempt_sandbox("a")
    assert provider.running() == []


async def test_seeding_a_plan_marks_the_episode_a_restart() -> None:
    provider = _Provider()
    server = _server(provider)
    restarts: list[EpisodeId] = []

    async def restart(request: _Request) -> None:
        restarts.append(request.episode_id)

    object.__setattr__(server, "checkpoint_restart", restart)

    await server.seed_attempt_sandbox(
        _request(),
        key="a",
        group=SandboxGroupSpec(env={"T": "1"}),
        verifier_mode="separate",
    )

    # The plan holds what Resources declared, so no checkpoint may export the episode.
    assert restarts == [_request().episode_id]


async def test_a_failed_release_is_left_to_the_episodes_cleanup() -> None:
    provider = _Provider()
    server = _server(provider)
    attempt, _ = await server.seed_attempt_sandbox(_request(), key="a")
    close = provider.close
    calls: list[str] = []

    async def failing_close(handle: SandboxHandle) -> None:
        calls.append(handle.sandbox_id)
        if len(calls) == 1:
            raise ConnectionResetError("provider went away")
        await close(handle)

    provider.close = failing_close

    await server.release_attempt_sandbox(attempt.key)
    assert provider.running() == ["sb-1"]
    await server.stop_attempt_sandbox(attempt.key)
    assert provider.running() == []


async def test_stopping_an_attempt_that_started_nothing_builds_no_provider() -> None:
    server = _server()

    await server.stop_attempt_sandbox("attempt/a")

    assert server._owned_sandboxes == {}


def test_an_attempt_sandbox_names_a_network_rule_and_a_lifetime() -> None:
    with pytest.raises(ValidationError, match="needs a network rule"):
        AttemptSandboxConfig(ttl_s=3600)
    with pytest.raises(ValidationError, match="ttl_s"):
        AttemptSandboxConfig(network="inherit")


def test_startup_builds_the_provider_of_a_server_that_starts_attempt_sandboxes() -> None:
    provider = _Provider()
    server = _server(provider)
    # A provider block whose class lends and applies the configured rule, so startup reaches the build.
    server.server_client.global_config_dict = {"attempt_sandboxes": {"docker": {}}}

    server.check_sandbox_provider()

    assert server.sandboxes.provider is provider
    # A server whose config is no AttemptSandboxEnvironmentServerConfig plans no attempt sandbox.
    plain = _Server(
        config=BaseEnvironmentServerConfig(
            name="environment", host="", port=0, entrypoint="", cleanup_timeout_seconds=10
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    with pytest.raises(TypeError, match="has no AttemptSandboxEnvironmentServerConfig"):
        plain.plan_attempt_sandbox(key="a")


async def test_a_shared_group_that_cannot_be_described_fails_verification_for_a_retry() -> None:
    provider = _Provider()
    server = _server(provider)
    attempt, _ = await server.seed_attempt_sandbox(_request(), key="a", verifier_mode="shared")

    async def gone(handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        raise ConnectionResetError("provider went away")

    provider.serialize_handle = gone
    with pytest.raises(NgFailureEvent) as error:
        await server.verifier_sandbox_access(_request(), attempt, partial_response="kept")

    # Never graded without its group: an infrastructure failure, retried, with the turn's evidence kept.
    assert _refusal(error) == ("verification", False)
    assert error.value.episode_evidence == {"partial_response": "kept"}
    await server.stop_attempt_sandbox(attempt.key)
    assert provider.running() == []


def test_startup_refuses_a_server_that_starts_attempt_sandboxes_without_declaring_it_owns_and_lends_them() -> None:
    undeclared = type("Undeclared", (_Server,), {"lends_sandboxes": False})
    server = undeclared(config=_server().config, server_client=MagicMock(spec=ServerClient))

    with pytest.raises(ValueError, match="sets lends_sandboxes = True and lists ATTEMPT_SANDBOX_BLOCKS"):
        server.check_sandbox_provider()


async def test_another_environment_server_type_runs_an_attempt_in_a_group_it_starts_and_stops() -> None:
    provider = _Provider()
    server = _server(provider)

    response = await server.run_request(_request())

    assert response.failure is None, response.failure
    # The agent and the shared verifier borrowed one group, which stopped once the verifier was done.
    assert response.result == "sb-1 sb-1"
    assert provider.running() == []


async def test_another_environment_server_types_cancelled_attempt_leaves_no_group_running() -> None:
    provider = _Provider()
    server = _server(provider, server_type=type("Waiting", (_Server,), {"turn": asyncio.Event()}))

    async with asyncio.TaskGroup() as tasks:
        episode = tasks.create_task(server.run_request(_request()))
        async with asyncio.timeout(5):
            while provider.running() != ["sb-1"]:
                await asyncio.sleep(0.01)
        episode.cancel()
    assert episode.cancelled()

    assert provider.running() == []
    assert server.sandboxes.keys == []
