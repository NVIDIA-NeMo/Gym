# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sandbox the Environment Server starts for an attempt when the Resources Server lends none."""

import asyncio
import json
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf
from pydantic import BaseModel, ValidationError

from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
    SingleAgentTurnResult,
)
from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.sandbox import (
    SandboxAccess,
    SandboxCapabilities,
    SandboxCreateError,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
    SandboxStatus,
)
from nemo_gym.server_runtime import (
    NG_SANDBOX_ACCESS_KEY,
    AttemptSandboxConfig,
    OwnedSandboxes,
    SingleAgentTurnRequest,
    SingleAgentTurnResponse,
    borrow,
)
from tests.helpers.single_agent_turn import _environment_server, _request, _Response


MODEL_HOST = "10.0.0.5"
# The model_server a rule names: only the rules that allow the model server name one.
MODEL_SERVER = {"model_only": "policy_model", "inherit": None}


class _Provider:
    """A provider that applies the model-only rule, as OpenSandbox does, and lends sandboxes to other processes."""

    name = "fake"
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "model_only"}))

    def __init__(self) -> None:
        self.boxes: dict[str, dict[str, Any]] = {}
        self.rules: list[tuple[str, list[str]]] = []
        self.fail_create: Exception | None = None
        self.commands: list[tuple[str, str | None]] = []
        self.exec_result = SandboxExecResult(stdout="", stderr=None, return_code=0)
        # The serialize call, counting from 1, that fails: the second describes the sandbox to the verifier.
        self.fail_serialize_at: int | None = None
        self.serializations = 0

    def network_options(self, rule: str, hosts: Sequence[str], provider_options: Mapping[str, Any]) -> dict[str, Any]:
        self.rules.append((rule, list(hosts)))
        return {**provider_options, "network_policy": {"allow": list(hosts)}}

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
        self.serializations += 1
        if self.serializations == self.fail_serialize_at:
            raise ConnectionResetError("provider went away")
        return {"sandbox_id": handle.sandbox_id, "scope": scope}

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        return SandboxHandle(sandbox_id=str(descriptor["sandbox_id"]), provider_name=self.name, raw=None)

    def running(self) -> list[str]:
        return [sandbox_id for sandbox_id, box in self.boxes.items() if box["state"] == "running"]


def _attempt_sandbox_config(**overrides: Any) -> dict[str, Any]:
    return {
        "image": "python:3.13-slim",
        "workdir": "/workspace",
        "ttl_s": 25200,
        "network": "model_only",
        "model_server": "policy_model",
    } | overrides


def _lending_server(
    provider: _Provider | None, *, agent_delay_s: float = 0.0, **config: Any
) -> tuple[SingleAgentTurnEnvironmentServer, Any]:
    """A lending server; with no ``provider``, none is built, so a test sees whether the server builds one."""
    base, client = _environment_server()
    config = SingleAgentTurnEnvironmentServerConfig.model_validate(
        base.config.model_dump()
        | {"sandbox_provider": "attempt_sandboxes", "sandbox_config": _attempt_sandbox_config()}
        | config
    )
    client.global_config_dict = OmegaConf.merge(
        client.global_config_dict,
        {"policy_model": {"responses_api_models": {"vllm_model": {"host": MODEL_HOST, "port": 8000}}}},
    )
    if agent_delay_s:
        client.slow_path = "/ng-rollout/rollout-a2/v1/responses"
    server = SingleAgentTurnEnvironmentServer(config=config, server_client=client)
    if provider is not None:
        server._owned_sandboxes[server._primary_sandbox_provider_field] = OwnedSandboxes(
            provider,
            state_dir=None,
            server_name="environment",
            provider_config_ref="attempt_sandboxes",
            global_config=client.global_config_dict,
        )
    return server, client


async def test_an_attempt_borrows_one_model_only_sandbox_for_its_turn_and_its_verification() -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    # A Resources Server whose verifier grades in the agent's sandbox.
    client.responses[0] = _Response({"resources_session_id": "resources-session", "verifier_mode": "shared"})
    # A verifier that echoes its whole request body back, as some do.
    echoing = dict(json.loads(client.responses[4].body))
    client.responses[4] = _Response(echoing | {NG_SANDBOX_ACCESS_KEY: {"connection": "echoed"}})

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    assert result.result.reward == 1.0
    # One sandbox, started with the rule that allows only the model server's host.
    assert list(provider.boxes) == ["sb-1"]
    assert provider.rules == [("model_only", [MODEL_HOST])]
    spec = provider.boxes["sb-1"]["spec"]
    assert (spec.image, spec.workdir, spec.ttl_s) == ("python:3.13-slim", "/workspace", 25200)
    assert spec.provider_options["network_policy"] == {"allow": [MODEL_HOST]}
    assert spec.metadata["task_id"] == "task"
    # The agent borrows it with operate scope, through the provider block that a borrower resolves.
    seed = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])
    assert seed.sandbox_access is not None
    assert seed.sandbox_access.connection.provider_config_ref == "attempt_sandboxes"
    assert seed.sandbox_access.connection.descriptor | {"workdir": None} == {
        "sandbox_id": "sb-1",
        "scope": "operate",
        "workdir": None,
    }
    assert seed.sandbox_access.workdir == "/workspace"
    # After the agent closed, the verifier is lent the same sandbox.
    paths = [path for _, path, _ in client.calls]
    assert paths.index("/v1/agent_sessions/close") < paths.index("/verify")
    verify_body = client.calls[paths.index("/verify")][2]["json"]
    lent = SandboxAccess.model_validate(verify_body[NG_SANDBOX_ACCESS_KEY])
    assert lent.connection.descriptor == seed.sandbox_access.connection.descriptor
    assert lent.workdir == seed.sandbox_access.workdir
    # The lent sandbox's access never reaches the stored result, even from a verifier that echoes it.
    assert NG_SANDBOX_ACCESS_KEY not in result.result.model_dump()
    # It is stopped once the episode ends.
    assert provider.running() == []
    assert server.sandboxes.keys == []


@pytest.mark.parametrize("supply_directory", [False, True])
async def test_local_episode_lends_the_agent_workspace_to_the_verifier_and_releases_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supply_directory: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = {"network": "inherit", "ttl_s": 25200}
    if supply_directory:
        settings["workdir"] = "project"
    server, client = _lending_server(None, sandbox_config=settings)
    configs = OmegaConf.merge(client.global_config_dict, {"attempt_sandboxes": {"local": {"workspace_root": "runs"}}})
    client.global_config_dict = configs
    client.responses[0] = _Response({"resources_session_id": "resources-session", "verifier_mode": "shared"})
    server.check_sandbox_provider()
    grants = []
    original = type(client).post

    async def borrow_during_request(self, server_name, url_path, **kwargs):
        reply = await original(self, server_name, url_path, **kwargs)
        if url_path not in {"/v1/agent_sessions", "/verify"}:
            return reply
        key = "sandbox_access" if url_path == "/v1/agent_sessions" else NG_SANDBOX_ACCESS_KEY
        grant = SandboxAccess.model_validate(self.calls[-1][2]["json"][key])
        grants.append(grant)
        workspace = await borrow(grant, named_configs=configs)
        try:
            if url_path == "/v1/agent_sessions":
                assert (await workspace.exec("printf 42 > answer")).return_code == 0
            else:
                assert (await workspace.exec("cat answer")).stdout == "42"
        finally:
            await workspace.disconnect()
        return reply

    monkeypatch.setattr(type(client), "post", borrow_during_request)
    result = await server.run_request(_request())
    assert result.failure is None, result.failure
    first, second = grants
    assert first == second
    directory = Path(first.workdir)
    if supply_directory:
        assert directory == tmp_path / "project" and (directory / "answer").read_text() == "42"
    else:
        assert directory.parent == tmp_path / "runs" and not directory.exists()
    with pytest.raises(ValueError, match="expired"):
        await borrow(first, named_configs=configs)


async def test_a_resources_server_that_lends_a_sandbox_of_its_own_fails_the_attempt_and_none_is_started() -> None:
    server, client = _lending_server(None)
    resources_access = {
        "connection": {"kind": "direct", "provider_config_ref": "task_sandboxes", "descriptor": {"id": "task"}},
        "workdir": "/repo",
    }
    client.responses[0] = _Response({"resources_session_id": "resources-session", "sandbox_access": resources_access})

    result = await server.run_request(_request())

    # Two owners of one attempt's sandbox is a configuration error, so retrying the attempt would not help.
    assert result.result is None
    assert result.failure.stage == "seed"
    assert result.failure.terminal is True
    assert "only borrows" in result.failure.failure_reason
    # No agent ran, and the Resources session, which stops its own sandbox, is still closed.
    assert [path for _, path, _ in client.calls] == ["/seed_session", "/close_session"]
    # No provider was built, not even by the cleanup that stops an attempt sandbox.
    assert server._owned_sandboxes == {}


async def test_a_tasks_own_field_never_reaches_the_verifier_as_lent_sandbox_access() -> None:
    """Only the attempt's owner lends the verifier a sandbox: a task field under the same key is dropped."""
    server, client = _environment_server()
    request = _request()
    request.task.task_input.task_data[NG_SANDBOX_ACCESS_KEY] = "task metadata"

    result = await server.run_request(request)

    assert result.failure is None, result.failure
    verify_body = next(kwargs["json"] for _, path, kwargs in client.calls if path == "/verify")
    assert NG_SANDBOX_ACCESS_KEY not in verify_body
    assert NG_SANDBOX_ACCESS_KEY not in result.result.model_dump()


async def test_a_sandbox_that_cannot_start_fails_the_attempt_for_a_retry_before_the_agent_runs() -> None:
    provider = _Provider()
    provider.fail_create = SandboxCreateError("provider unreachable")
    server, client = _lending_server(provider)

    result = await server.run_request(_request())

    assert result.result is None
    assert result.failure is not None
    # An infrastructure failure: retried on a fresh attempt, never graded.
    assert result.failure.terminal is False
    assert result.failure.stage == "seed"
    assert "provider unreachable" in result.failure.failure_reason
    paths = [path for _, path, _ in client.calls]
    assert "/v1/agent_sessions" not in paths
    assert "/verify" not in paths
    # The Resources session it seeded is still closed.
    assert paths == ["/seed_session", "/close_session"]


async def test_the_workdir_is_created_from_root_before_lending() -> None:
    provider = _Provider()
    server, client = _lending_server(provider, sandbox_config=_attempt_sandbox_config(workdir="/task dir"))

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    assert provider.commands == [("mkdir -p '/task dir'", "/")]
    seed = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])
    assert seed.sandbox_access.workdir == "/task dir"


async def test_a_failed_workdir_setup_stops_the_sandbox_before_lending() -> None:
    provider = _Provider()
    provider.exec_result = SandboxExecResult(stdout="", stderr="read-only filesystem", return_code=1)
    server, client = _lending_server(provider)

    result = await server.run_request(_request())

    assert (result.failure.stage, result.failure.terminal) == ("seed", False)
    assert "read-only filesystem" in result.failure.failure_reason
    assert provider.serializations == 0
    assert [path for _, path, _ in client.calls] == ["/seed_session", "/close_session"]
    assert list(provider.boxes) == ["sb-1"]
    assert provider.running() == []


async def test_a_failed_agent_turn_still_stops_the_sandbox() -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[2] = ConnectionResetError("agent went away")

    result = await server.run_request(_request())

    assert result.failure is not None
    assert list(provider.boxes) == ["sb-1"]
    assert provider.running() == []


async def test_a_cancelled_attempt_stops_its_sandbox_after_closing_the_agent(caplog: pytest.LogCaptureFixture) -> None:
    provider = _Provider()
    server, client = _lending_server(provider, agent_delay_s=0.2)
    # Cancellation interrupts the agent call before it consumes its reply and skips verification.
    del client.responses[4]
    del client.responses[2]
    stops: list[str] = []
    close = provider.close

    async def recording_close(handle: SandboxHandle) -> None:
        stops.append([path for _, path, _ in client.calls][-1])
        await close(handle)

    provider.close = recording_close

    async with asyncio.TaskGroup() as tasks:
        episode = tasks.create_task(server.run_request(_request()))
        async with asyncio.timeout(5):
            while not any(path == client.slow_path for _, path, _ in client.calls):
                await asyncio.sleep(0.01)
        episode.cancel()

    assert episode.cancelled()
    assert "Episode cleanup failed" not in caplog.text
    assert provider.running() == []
    # The agent session was closed before its sandbox stopped.
    assert stops == ["/v1/agent_sessions/close"]


async def test_the_attempt_is_marked_for_restart_before_its_sandbox_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _Provider()
    server, _ = _lending_server(provider)
    sandboxes_at_restart: list[list[str]] = []

    async def record_restart(self: SingleAgentTurnEnvironmentServer, request: SingleAgentTurnRequest) -> None:
        sandboxes_at_restart.append(list(provider.boxes))

    monkeypatch.setattr(type(server), "checkpoint_restart", record_restart)

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    assert sandboxes_at_restart == [[]]


async def test_overlapping_attempts_on_one_owner_have_distinct_sandboxes() -> None:
    provider = _Provider()
    first, first_client = _lending_server(provider, agent_delay_s=0.2)
    second, second_client = _lending_server(None, agent_delay_s=0.2)
    # Separate scripted clients for the two requests, sharing the worker's actual sandbox owner.
    second._owned_sandboxes["sandbox_provider"] = first.sandboxes

    async with asyncio.timeout(5):
        results = await asyncio.gather(first.run_request(_request()), second.run_request(_request()))

    assert [result.failure for result in results] == [None, None]
    descriptors = [
        client.calls[1][2]["json"]["sandbox_access"]["connection"]["descriptor"]
        for client in (first_client, second_client)
    ]
    assert {descriptor["sandbox_id"] for descriptor in descriptors} == {"sb-1", "sb-2"}
    assert provider.running() == []


def test_the_attempt_sandbox_needs_a_network_rule() -> None:
    with pytest.raises(ValidationError, match="network rule"):
        AttemptSandboxConfig.model_validate(_attempt_sandbox_config(network=None, model_server=None))


@pytest.mark.parametrize("ttl", [None, 0, -1, float("inf"), float("nan")])
def test_the_attempt_sandbox_needs_a_positive_finite_lifetime(ttl: float | None) -> None:
    with pytest.raises(ValidationError, match="ttl_s"):
        AttemptSandboxConfig.model_validate(_attempt_sandbox_config(ttl_s=ttl))


def test_the_provider_and_the_sandbox_settings_come_together() -> None:
    base, _ = _environment_server()
    with pytest.raises(ValidationError, match="together"):
        SingleAgentTurnEnvironmentServerConfig.model_validate(
            base.config.model_dump() | {"sandbox_provider": "attempt_sandboxes"}
        )
    with pytest.raises(ValidationError, match="together"):
        SingleAgentTurnEnvironmentServerConfig.model_validate(
            base.config.model_dump() | {"sandbox_config": _attempt_sandbox_config()}
        )


@pytest.mark.parametrize(
    ("provider_block", "network", "refusal"),
    [
        # Docker cannot restrict a container's egress to a list of hosts.
        ({"docker": {}}, "model_only", "cannot apply network 'model_only'"),
        # Local borrowers share the host network and cannot enforce model-only egress.
        ({"local": {}}, "model_only", "cannot apply network 'model_only'"),
    ],
)
def test_startup_refuses_a_provider_that_cannot_lend_the_attempt_sandbox(
    provider_block: dict[str, Any], network: str, refusal: str
) -> None:
    server, client = _lending_server(_Provider())
    config = SingleAgentTurnEnvironmentServerConfig.model_validate(
        server.config.model_dump()
        | {"sandbox_config": _attempt_sandbox_config(network=network, model_server=MODEL_SERVER[network])}
    )
    server = SingleAgentTurnEnvironmentServer(config=config, server_client=client)
    client.global_config_dict = OmegaConf.merge(client.global_config_dict, {"attempt_sandboxes": provider_block})

    with pytest.raises(ValueError, match=refusal):
        server.check_sandbox_provider()


def test_a_server_without_a_sandbox_provider_checks_nothing_at_startup() -> None:
    server, _ = _environment_server()

    server.check_sandbox_provider()

    assert server._owned_sandboxes == {}


async def test_a_sandbox_that_cannot_be_lent_to_the_verifier_fails_the_attempt_for_a_retry() -> None:
    provider = _Provider()
    provider.fail_serialize_at = 2
    server, client = _lending_server(provider)
    client.responses[0] = _Response({"resources_session_id": "resources-session", "verifier_mode": "shared"})

    result = await server.run_request(_request())

    assert result.result is None
    assert result.failure.terminal is False
    assert result.failure.stage == "verification"
    assert "/verify" not in [path for _, path, _ in client.calls]
    assert provider.running() == []


def test_no_episode_result_type_declares_a_sandbox_field() -> None:
    """The lent sandbox reaches /verify only on the wire: no verify response or episode result type declares it, so
    no stored result can carry a sandbox descriptor."""
    carried: list[str] = []

    def walk(model: type[BaseModel], prefix: str, seen: set[type]) -> None:
        if model in seen:
            return
        seen.add(model)
        for name, field in model.model_fields.items():
            if name in {"sandbox_access", "descriptor", "connection", "provider_config_ref"} or field.alias == (
                NG_SANDBOX_ACCESS_KEY
            ):
                carried.append(f"{prefix}.{name}")
            stack = [field.annotation]
            while stack:
                current = stack.pop()
                if isinstance(current, type) and issubclass(current, BaseModel):
                    walk(current, f"{prefix}.{name}", seen)
                stack.extend(typing.get_args(current))

    walk(SingleAgentTurnResponse, "SingleAgentTurnResponse", set())
    walk(SingleAgentTurnResult, "SingleAgentTurnResult", set())

    assert carried == []


@pytest.mark.parametrize(
    ("grants", "network", "tool_servers", "refused"),
    [
        ({"resources_tool_transports": ["direct_http"]}, "model_only", [], True),
        ({"resources_tool_transports": ["mcp"]}, "model_and_tools", ["resources"], False),
        ({}, "model_only", [], False),
    ],
)
def test_startup_refuses_a_rule_that_blocks_the_tools_an_episode_grants(
    grants: dict[str, Any], network: str, tool_servers: list[str], refused: bool
) -> None:
    sandbox_config = _attempt_sandbox_config(network=network, tool_servers=tool_servers)
    server, client = _lending_server(None, sandbox_config=sandbox_config, **grants)
    # An OpenSandbox deployment that enforces egress allowlists, so it can apply every restricted rule.
    opensandbox = {"opensandbox": {"networking": {"enforces_network_policy": True}}}
    client.global_config_dict = OmegaConf.merge(client.global_config_dict, {"attempt_sandboxes": opensandbox})

    if refused:
        with pytest.raises(ValueError, match=r"does not allow \['resources'\]"):
            server.check_sandbox_provider()
    else:
        server.check_sandbox_provider()
        assert "sandbox_provider" in server._owned_sandboxes


def test_the_attempt_sandbox_must_outlive_the_episode_and_its_cleanup() -> None:
    base, _ = _environment_server()
    with pytest.raises(ValidationError, match="must exceed"):
        SingleAgentTurnEnvironmentServerConfig.model_validate(
            base.config.model_dump()
            | {
                "sandbox_provider": "attempt_sandboxes",
                "sandbox_config": _attempt_sandbox_config(ttl_s=3600),
                "default_episode_timeout_seconds": 3600,
            }
        )


@pytest.mark.parametrize("legacy_owner", [False, True], ids=["environment", "resources-before-upgrade"])
async def test_replacement_episode_lends_the_saved_workspace_and_skips_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_owner: bool
) -> None:
    from nemo_gym.core import EpisodeId
    from nemo_gym.server_runtime import EnvironmentParticipant, write_participant_state
    from tests.unit_tests.server_runtime.test_checkpoint_sandbox import FakeSnapshotProvider

    provider = FakeSnapshotProvider()

    def environment(*, delay=0.0):
        server, client = _lending_server(
            None,
            agent_delay_s=delay,
            checkpoint_workspace=True,
            sandbox_config=_attempt_sandbox_config(network="inherit", model_server=None),
        )
        server._owned_sandboxes["sandbox_provider"] = OwnedSandboxes(
            provider,
            state_dir=tmp_path,
            server_name="environment",
            provider_config_ref="attempt_sandboxes",
            global_config=client.global_config_dict,
        )
        server._checkpoint = EnvironmentParticipant(
            mode="exported", sandbox_owner=lambda: server.sandboxes, legacy_workspace_owner="resources"
        )
        return server, client

    original, client = environment(delay=1)
    request = _request()
    running = asyncio.create_task(original.run_request(request))
    try:
        async with asyncio.timeout(5):
            while not any(path == client.slow_path for _, path, _ in client.calls):
                if running.done():
                    pytest.fail(str(running.result()))
                await asyncio.sleep(0.01)
        [key] = original.sandboxes.keys
        first = original.sandboxes.get(key)
        await first.exec("recorded before crash")
        [record] = await original._checkpoint.export([request.episode_id], checkpoint_id="checkpoint1")
        assert record.boundary["next"] == "invoke_agent"
        first_id = first.sandbox_id
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    fresh, fresh_client = environment()
    checkpoint = tmp_path / "saved"
    environment_record = record.to_json_record()
    if legacy_owner:
        # Before the migration the snapshot lived in the Resources participant file. The
        # Environment participant only recorded that its agent had borrowed the task.
        handles = environment_record["boundary"]["handles"]
        handles.update(borrowed_sandbox=True, attempt_sandbox=None)
        resources_record = {
            "episode_id": environment_record["episode_id"],
            "session_id": handles["resources_session_id"],
            "state": {
                "version": 1,
                "workdir": "/workspace",
                "sandboxes": {"task": environment_record.pop("sandbox_snapshot")},
            },
        }
        write_participant_state(
            checkpoint, kind="resources", instance="resources", checkpoint_id="checkpoint1", records=[resources_record]
        )
        fresh_client.responses.insert(1, _Response({}))
    write_participant_state(
        checkpoint,
        kind="environment",
        instance="environment",
        checkpoint_id="checkpoint1",
        records=[environment_record],
    )
    _, saved, _ = fresh._checkpoint.read_restore_records(
        checkpoint, instance="environment", scope={request.episode_id.capture_key}
    )
    fresh._checkpoint.restore_records(saved)
    await fresh._checkpoint.open_admission()
    request.episode_id = EpisodeId(rollout_id=request.episode_id.rollout_id, attempt=request.episode_id.attempt + 1)
    # A transient provider failure must keep the saved boundary available and the
    # participant sessions intact. The same request can then resume the saved files.
    with monkeypatch.context() as patch:

        async def unavailable(self, states):
            raise RuntimeError("temporarily unavailable")

        patch.setattr(type(fresh.sandboxes), "restore", unavailable)
        failed = await fresh.run_request(request)
    assert failed.failure is not None
    assert not fresh_client.calls
    assert fresh._checkpoint.status_extra()["unclaimed"] == [request.episode_id.capture_key]
    result = await fresh.run_request(request)
    assert result.failure is None, result.failure
    grant = next(kw["json"]["sandbox_access"] for _, path, kw in fresh_client.calls if path == "/v1/agent_sessions")
    restored_id = grant["connection"]["descriptor"]["sandbox_id"]
    if legacy_owner:
        [rebind] = [kw["json"] for _, path, kw in fresh_client.calls if path == "/prepare_sandbox"]
        assert rebind["restored"] is True
        assert rebind["sandbox_access"] == grant
    assert restored_id != first_id
    assert provider.files(restored_id).count("recorded before crash") == 1
    assert not fresh.sandboxes.keys
    assert provider.boxes[restored_id]["state"] == "stopped"
    await fresh._checkpoint.release(frozenset())
    assert not provider.snapshots


@pytest.mark.parametrize("wrong", ["checkpoint", "session", "attempt", "missing_snapshot"])
def test_incomplete_or_unrelated_resources_checkpoints_cannot_replace_an_attempt(tmp_path: Path, wrong: str) -> None:
    from nemo_gym.server_runtime import EnvironmentParticipant, write_participant_state

    episode = {"rollout_id": "original", "attempt": 2}
    handles = {"resources_session_id": "session", "agent_session_id": "agent", "borrowed_sandbox": True}
    environment = {
        "episode_id": episode,
        "task_digest": "original-task",
        "boundary": {"next": "invoke_agent", "handles": handles},
    }
    resource = {
        "episode_id": episode if wrong != "attempt" else {"rollout_id": "original", "attempt": 1},
        "session_id": "other" if wrong == "session" else "session",
        "state": {"version": 1, "workdir": "/work", "capture_ready": False},
    }
    write_participant_state(tmp_path, kind="environment", instance="env", checkpoint_id="c1", records=[environment])
    write_participant_state(
        tmp_path,
        kind="resources",
        instance="tasks",
        checkpoint_id="other" if wrong == "checkpoint" else "c1",
        records=[resource],
    )
    participant = EnvironmentParticipant(mode="exported", legacy_workspace_owner="tasks")
    with pytest.raises(
        ValueError, match="different checkpoints|Missing resources session|neither a resumable workspace"
    ):
        participant.read_restore_records(tmp_path, instance="env", scope={"original-a2"})
