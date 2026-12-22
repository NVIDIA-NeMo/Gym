# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LentSandboxes on the local sandbox provider, in a temporary working directory."""

import asyncio
import logging
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import anyio
import pytest
from aiohttp import ClientResponseError
from fastapi import HTTPException

from nemo_gym.core.episode_types import TaskId
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.config import SandboxConfig
from nemo_gym.sandbox.providers.local.provider import LocalProvider
from nemo_gym.server_runtime import sandbox_lending
from nemo_gym.server_runtime.base_resources_server import ResourcesSeedRejectedError
from nemo_gym.server_runtime.sandbox_lending import LentSandboxes


TASK = TaskId(taskset="lending:test", task_id="t" * 80)


@pytest.fixture
def workdir(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(sandbox_lending, "get_global_config_dict", lambda: {"sandbox": {"local": {}}})
    # The local provider cannot be reattached from another process, so it has no descriptor of its own.
    monkeypatch.setattr(AsyncSandbox, "serialize", AsyncMock(return_value={"sandbox_id": "local"}))
    return tmp_path / "workspace"


@pytest.fixture
def started(monkeypatch) -> list:
    specs = []
    real_start = AsyncSandbox.start

    async def start(self: AsyncSandbox, spec) -> None:
        specs.append(spec)
        await real_start(self, spec)

    monkeypatch.setattr(AsyncSandbox, "start", start)
    return specs


@pytest.fixture
def stopped(monkeypatch) -> list[str]:
    """The ids of the sandboxes the provider closed, in order."""
    stopped: list[str] = []
    real_close = LocalProvider.close

    async def close(self: LocalProvider, handle) -> None:
        await real_close(self, handle)
        stopped.append(handle.sandbox_id)

    monkeypatch.setattr(LocalProvider, "close", close)
    return stopped


def _lender(workdir: Path, **options: object) -> LentSandboxes:
    config = SandboxConfig(ttl_s=60, metadata={"team": "gym"})
    return LentSandboxes("sandbox", config, image="unused-by-the-local-provider", workdir=str(workdir), **options)


async def test_lend_starts_one_sandbox_per_session_and_release_stops_it(workdir, started, stopped) -> None:
    lender = _lender(workdir)

    access = await lender.lend("session", TASK, files={str(workdir / "images" / "0.png"): b"png"})
    again = await lender.lend("session", TASK, files={str(workdir / "other.png"): b"ignored"})

    assert access == again
    assert access.workdir == str(workdir)
    assert access.connection.provider_config_ref == "sandbox"
    assert access.connection.descriptor == {"sandbox_id": "local"}
    # The harness gets an operate descriptor: it may use the sandbox, but only this server stops it.
    AsyncSandbox.serialize.assert_awaited_with(scope="operate")
    assert (workdir / "images" / "0.png").read_bytes() == b"png"
    assert not (workdir / "other.png").exists(), "a repeated lend must not start a second sandbox"
    assert len(started) == 1
    spec = started[0]
    assert spec.ttl_s == 60 and spec.workdir == str(workdir)
    assert spec.metadata == {"team": "gym", "task_id": "t" * 63}

    sandbox = lender.get("session")
    await lender.release("session")
    await lender.release("session")
    assert stopped == [sandbox.sandbox_id]
    assert lender.get("session") is None


async def test_lend_can_start_an_empty_sandbox(workdir, started, stopped) -> None:
    lender = _lender(workdir)

    await lender.lend("session", TASK)

    assert started[0].files == {}
    await lender.release_all()
    assert len(stopped) == 1


async def test_a_failed_stop_keeps_the_sandbox_so_a_close_can_retry(workdir, started, monkeypatch) -> None:
    lender = _lender(workdir)
    await lender.lend("session", TASK)
    real_close = LocalProvider.close
    monkeypatch.setattr(LocalProvider, "close", AsyncMock(side_effect=RuntimeError("provider down")))

    with pytest.raises(RuntimeError, match="provider down"):
        await lender.release("session")
    assert lender.get("session") is not None

    monkeypatch.setattr(LocalProvider, "close", real_close)
    await lender.release("session")
    assert lender.get("session") is None


async def test_release_all_stops_every_sandbox_and_logs_a_failed_stop(workdir, started, monkeypatch, caplog) -> None:
    lender = _lender(workdir)
    await lender.lend("ok", TASK)
    await lender.lend("stuck", TASK)
    stuck = lender.get("stuck")
    real_close = LocalProvider.close

    async def close(self: LocalProvider, handle) -> None:
        if handle.sandbox_id == stuck.sandbox_id:
            raise RuntimeError("provider down")
        await real_close(self, handle)

    monkeypatch.setattr(LocalProvider, "close", close)
    with caplog.at_level(logging.ERROR, logger=sandbox_lending.__name__):
        await lender.release_all()

    assert lender.get("ok") is None
    assert lender.get("stuck") is stuck
    assert "resources session stuck" in caplog.text


async def test_a_sandbox_that_cannot_be_described_is_stopped_and_not_kept(
    workdir, started, stopped, monkeypatch
) -> None:
    monkeypatch.setattr(AsyncSandbox, "serialize", AsyncMock(side_effect=RuntimeError("no descriptor")))
    lender = _lender(workdir)

    with pytest.raises(RuntimeError, match="no descriptor"):
        await lender.lend("session", TASK)

    assert len(stopped) == 1
    assert lender.get("session") is None


async def test_release_finishes_the_stop_when_the_close_is_cancelled(workdir, started, monkeypatch) -> None:
    lender = _lender(workdir)
    await lender.lend("session", TASK)
    sandbox = lender.get("session")
    finished: list[str] = []

    async def close(self: LocalProvider, handle) -> None:
        # A checkpoint where an unshielded stop would be cancelled with its request.
        await anyio.sleep(0)
        finished.append(handle.sandbox_id)

    monkeypatch.setattr(LocalProvider, "close", close)
    with anyio.CancelScope() as scope:
        scope.cancel()
        await lender.release("session")

    assert finished == [sandbox.sandbox_id]
    assert lender.get("session") is None


async def test_a_stop_that_hangs_times_out_and_keeps_the_sandbox(workdir, started, monkeypatch) -> None:
    lender = _lender(workdir)
    await lender.lend("session", TASK)
    monkeypatch.setattr(sandbox_lending, "STOP_TIMEOUT_S", 0.05)

    async def close(self: LocalProvider, handle) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(LocalProvider, "close", close)
    release = asyncio.create_task(lender.release("session"))
    done, _ = await asyncio.wait({release}, timeout=5)

    assert done == {release}, "release() must give up on a stop that hangs"
    with pytest.raises(TimeoutError):
        release.result()
    assert lender.get("session") is not None


async def test_release_all_stops_the_sandboxes_concurrently(workdir, started, monkeypatch) -> None:
    lender = _lender(workdir)
    for session in ("a", "b", "c"):
        await lender.lend(session, TASK)
    entered: list[str] = []
    all_entered = asyncio.Event()

    async def close(self: LocalProvider, handle) -> None:
        # Each stop waits until all three have started, so stops run one at a time would never finish.
        entered.append(handle.sandbox_id)
        if len(entered) == 3:
            all_entered.set()
        await all_entered.wait()

    monkeypatch.setattr(LocalProvider, "close", close)
    await asyncio.wait_for(lender.release_all(), timeout=5)

    assert len(entered) == 3
    assert all(lender.get(session) is None for session in ("a", "b", "c"))


async def test_a_lend_cancelled_while_describing_the_sandbox_still_stops_it(workdir, monkeypatch) -> None:
    lender = _lender(workdir)
    seed = anyio.CancelScope()
    finished: list[str] = []

    async def serialize(self: AsyncSandbox, *, scope: str | None = None) -> dict[str, str]:
        # The seed request is cancelled while the new sandbox is being described.
        seed.cancel()
        await anyio.sleep(0)
        return {"sandbox_id": "local"}

    async def close(self: LocalProvider, handle) -> None:
        # A checkpoint where an unshielded stop would be cancelled with the seed.
        await anyio.sleep(0)
        finished.append(handle.sandbox_id)

    monkeypatch.setattr(AsyncSandbox, "serialize", serialize)
    monkeypatch.setattr(LocalProvider, "close", close)
    with seed:
        await lender.lend("session", TASK)

    assert len(finished) == 1
    assert lender.get("session") is None


async def test_a_lend_cancelled_while_delivering_files_still_stops_the_sandbox(workdir, monkeypatch) -> None:
    lender = _lender(workdir)
    seed = anyio.CancelScope()
    closed: list[object] = []
    real_close = LocalProvider.close

    async def upload_file(self: LocalProvider, handle, source_path, target_path) -> None:
        # The seed request is cancelled while the new sandbox receives its files.
        seed.cancel()
        await anyio.sleep(0)

    async def close(self: LocalProvider, handle) -> None:
        # A checkpoint where a stop that is not shielded is cancelled with the seed, as start()'s own stop is.
        await anyio.sleep(0)
        await real_close(self, handle)
        closed.append(handle)

    monkeypatch.setattr(LocalProvider, "upload_file", upload_file)
    monkeypatch.setattr(LocalProvider, "close", close)
    with seed:
        await lender.lend("session", TASK, files={str(workdir / "0.png"): b"png"})

    assert len(closed) == 1, "the sandbox must be stopped although the seed was cancelled"
    assert lender.get("session") is None
    await lender.release_all()
    assert len(closed) == 1, "nothing is left for the shutdown to stop"


def _stop_failing_first(monkeypatch, failure) -> list[str]:
    """Make the provider's first close fail by calling ``failure``, and record each later close, which really closes."""
    stopped: list[str] = []
    real_close = LocalProvider.close
    calls = 0

    async def close(self: LocalProvider, handle) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            await failure()
        await real_close(self, handle)
        stopped.append(handle.sandbox_id)

    monkeypatch.setattr(LocalProvider, "close", close)
    return stopped


async def _provider_down() -> None:
    raise RuntimeError("provider down")


async def _hang() -> None:
    await asyncio.Event().wait()


@pytest.mark.parametrize("failure", [_provider_down, _hang], ids=["stop fails", "stop hangs"])
@pytest.mark.parametrize("cleanup", ["release", "release_all"])
async def test_a_failed_seed_whose_stop_fails_is_stopped_later(
    workdir, started, monkeypatch, failure, cleanup
) -> None:
    monkeypatch.setattr(sandbox_lending, "STOP_TIMEOUT_S", 0.05)
    monkeypatch.setattr(AsyncSandbox, "serialize", AsyncMock(side_effect=RuntimeError("no descriptor")))
    stopped = _stop_failing_first(monkeypatch, failure)
    lender = _lender(workdir)

    with pytest.raises(RuntimeError, match="no descriptor"):
        await lender.lend("session", TASK)
    assert lender.get("session") is None, "a failed seed's sandbox is never lent"

    if cleanup == "release":
        await lender.release("session")
        await lender.release("session")
    else:
        await lender.release_all()
        await lender.release_all()
    assert len(stopped) == 1 and len(started) == 1


async def test_a_repeated_seed_stops_the_failed_seed_s_sandbox_before_it_starts_another(
    workdir, started, monkeypatch
) -> None:
    describe = AsyncMock(side_effect=[RuntimeError("no descriptor"), {"sandbox_id": "local"}])
    monkeypatch.setattr(AsyncSandbox, "serialize", describe)
    stopped = _stop_failing_first(monkeypatch, _provider_down)
    lender = _lender(workdir)
    with pytest.raises(RuntimeError, match="no descriptor"):
        await lender.lend("session", TASK)
    assert stopped == [], "the first stop failed"

    # The second seed first stops the sandbox the first seed left, and only then starts its own.
    access = await lender.lend("session", TASK)

    assert len(started) == 2
    assert len(stopped) == 1 and stopped[0] != lender.get("session").sandbox_id
    assert access.connection.descriptor == {"sandbox_id": "local"}
    await lender.release("session")
    assert len(stopped) == 2


async def test_a_repeated_seed_fails_while_the_failed_seed_s_sandbox_cannot_be_stopped(
    workdir, started, monkeypatch
) -> None:
    monkeypatch.setattr(AsyncSandbox, "serialize", AsyncMock(side_effect=RuntimeError("no descriptor")))
    lender = _lender(workdir)
    real_close = LocalProvider.close
    monkeypatch.setattr(LocalProvider, "close", AsyncMock(side_effect=RuntimeError("provider down")))
    with pytest.raises(RuntimeError, match="no descriptor"):
        await lender.lend("session", TASK)

    with pytest.raises(RuntimeError, match="provider down"):
        await lender.lend("session", TASK)
    assert len(started) == 1, "no second sandbox starts while the first one may still run"

    monkeypatch.setattr(LocalProvider, "close", real_close)
    await lender.release("session")
    assert lender.get("session") is None


class _RecordingSandbox:
    """Stands in for AsyncSandbox on a provider this test cannot start: records the provider and the spec."""

    created: list["_RecordingSandbox"] = []

    def __init__(self, provider) -> None:
        self.provider = provider
        self.spec = None
        _RecordingSandbox.created.append(self)

    async def start(self, spec) -> None:
        self.spec = spec

    async def serialize(self, *, scope: str) -> dict:
        return {"sandbox_id": "recorded"}

    async def stop(self, *, timeout_s: float | None = None) -> None:
        pass


def test_model_only_needs_a_model_server_and_no_explicit_network_policy() -> None:
    with pytest.raises(ValueError, match="needs model_server"):
        LentSandboxes("sandbox", SandboxConfig(), image=None, workdir="/workspace", network_access="model_only")
    with pytest.raises(ValueError, match="not both"):
        LentSandboxes(
            "sandbox",
            SandboxConfig(provider_options={"network_policy": {"defaultAction": "deny"}}),
            image=None,
            workdir="/workspace",
            network_access="model_only",
            model_server="policy_model",
        )


async def test_model_only_lends_a_sandbox_that_reaches_only_the_model_server(monkeypatch) -> None:
    monkeypatch.setattr(sandbox_lending, "get_global_config_dict", lambda: {"sandbox": {"opensandbox": {}}})
    asked = []

    def server_url(name: str) -> str:
        asked.append(name)
        return "http://10.1.2.3:8000"

    monkeypatch.setattr(sandbox_lending, "get_server_url", server_url)
    monkeypatch.setattr(_RecordingSandbox, "created", [])
    monkeypatch.setattr(sandbox_lending, "AsyncSandbox", _RecordingSandbox)
    lender = LentSandboxes(
        "sandbox",
        SandboxConfig(provider_options={"keep": True}),
        image="task-image",
        workdir="/workspace",
        network_access="model_only",
        model_server="policy_model",
    )

    await lender.lend("session", TASK)

    (sandbox,) = _RecordingSandbox.created
    assert asked == ["policy_model"]
    assert sandbox.provider == {"opensandbox": {}}
    assert sandbox.spec.provider_options == {
        "keep": True,
        "network_policy": {"defaultAction": "deny", "egress": [{"action": "allow", "target": "10.1.2.3"}]},
    }


def test_model_and_tools_needs_tool_servers_and_only_it_takes_them() -> None:
    with pytest.raises(ValueError, match="needs tool_servers"):
        LentSandboxes(
            "sandbox",
            SandboxConfig(),
            image=None,
            workdir="/workspace",
            network_access="model_and_tools",
            model_server="policy_model",
        )
    with pytest.raises(ValueError, match="needs model_server"):
        LentSandboxes(
            "sandbox",
            SandboxConfig(),
            image=None,
            workdir="/workspace",
            network_access="model_and_tools",
            tool_servers=["agentic_mme"],
        )
    for network_access in ("inherit", "model_only"):
        with pytest.raises(ValueError, match="only to network_access model_and_tools"):
            LentSandboxes(
                "sandbox",
                SandboxConfig(),
                image=None,
                workdir="/workspace",
                network_access=network_access,
                model_server="policy_model",
                tool_servers=["agentic_mme"],
            )


async def test_model_and_tools_lends_a_sandbox_that_reaches_the_model_and_tool_servers(monkeypatch) -> None:
    monkeypatch.setattr(sandbox_lending, "get_global_config_dict", lambda: {"sandbox": {"opensandbox": {}}})
    urls = {
        "policy_model": "http://10.1.2.3:8000",
        "agentic_mme": "http://10.4.5.6:9000",
        "search": "http://10.1.2.3:7000",
    }
    asked = []

    def server_url(name: str) -> str:
        asked.append(name)
        return urls[name]

    monkeypatch.setattr(sandbox_lending, "get_server_url", server_url)
    monkeypatch.setattr(_RecordingSandbox, "created", [])
    monkeypatch.setattr(sandbox_lending, "AsyncSandbox", _RecordingSandbox)
    lender = LentSandboxes(
        "sandbox",
        SandboxConfig(),
        image="task-image",
        workdir="/workspace",
        network_access="model_and_tools",
        model_server="policy_model",
        tool_servers=["agentic_mme", "search"],
    )

    await lender.lend("session", TASK)

    (sandbox,) = _RecordingSandbox.created
    assert asked == ["policy_model", "agentic_mme", "search"]
    # One rule per host: the tool server that shares the model server's host adds no rule of its own.
    assert sandbox.spec.provider_options == {
        "network_policy": {
            "defaultAction": "deny",
            "egress": [{"action": "allow", "target": "10.1.2.3"}, {"action": "allow", "target": "10.4.5.6"}],
        },
    }


async def test_model_only_on_a_provider_without_network_policies_is_refused_before_a_sandbox_starts(
    workdir, started, monkeypatch
) -> None:
    monkeypatch.setattr(sandbox_lending, "get_server_url", lambda name: "http://10.1.2.3:8000")
    lender = LentSandboxes(
        "sandbox",
        SandboxConfig(),
        image=None,
        workdir=str(workdir),
        network_access="model_only",
        model_server="policy_model",
    )

    with pytest.raises(ResourcesSeedRejectedError, match="requires the OpenSandbox network-policy provider") as error:
        await lender.lend("session", TASK)

    assert error.value.status_code == 422
    assert started == []
    assert lender.get("session") is None


async def test_inherit_leaves_the_provider_network_alone(workdir, started) -> None:
    lender = _lender(workdir)

    await lender.lend("session", TASK)

    assert "network_policy" not in started[0].provider_options
    await lender.release_all()


async def test_a_lend_gives_its_sandbox_its_own_image_env_and_setup(workdir, started, stopped) -> None:
    lender = _lender(workdir)
    set_up: list[AsyncSandbox] = []

    async def setup(sandbox: AsyncSandbox) -> None:
        # Runs against the started sandbox, its files delivered, before it is lent.
        assert (workdir / "guide.md").read_text() == "read me"
        set_up.append(sandbox)

    await lender.lend(
        "session", TASK, files={str(workdir / "guide.md"): "read me"}, image="row-image", env={"API": "x"}, setup=setup
    )

    assert started[0].image == "row-image" and started[0].env["API"] == "x"
    assert set_up == [lender.get("session")]


async def test_a_setup_that_fails_stops_the_sandbox_and_fails_the_lend(workdir, started, stopped) -> None:
    lender = _lender(workdir)

    async def setup(sandbox: AsyncSandbox) -> None:
        raise RuntimeError("setup failed")

    with pytest.raises(RuntimeError, match="setup failed"):
        await lender.lend("session", TASK, setup=setup)

    # start_with_setup() stops it, and the lend's own stop then finds it stopped.
    assert len({id(sandbox) for sandbox in stopped}) == 1 and lender.get("session") is None


async def test_a_lend_cancelled_while_its_sandbox_starts_cuts_the_start_by_default(workdir, monkeypatch) -> None:
    # Without start_timeout_s a cancel cuts the start as it cuts any await, and the lend stops the sandbox it began.
    lender = _lender(workdir)
    entered = anyio.Event()
    stops: list[AsyncSandbox] = []

    async def start(self: AsyncSandbox, *_: object, **__: object) -> None:
        entered.set()
        await anyio.sleep_forever()

    async def stop(self: AsyncSandbox, **_: object) -> None:
        stops.append(self)

    monkeypatch.setattr(AsyncSandbox, "start", start)
    monkeypatch.setattr(AsyncSandbox, "stop", stop)
    with anyio.fail_after(5):
        async with anyio.create_task_group() as group:
            group.start_soon(lender.lend, "session", TASK)
            await entered.wait()
            group.cancel_scope.cancel()

    assert len(stops) == 1 and lender.get("session") is None


async def test_with_a_start_time_limit_a_lend_cancelled_while_its_sandbox_is_created_stops_it_once_it_returns(
    workdir, monkeypatch, caplog
) -> None:
    # A create cut in flight would leave a sandbox whose id the provider never returned, so with start_timeout_s the
    # create runs to its end.
    lender = _lender(workdir, start_timeout_s=60)
    seed = anyio.CancelScope()
    created: list[object] = []
    closed: list[object] = []
    real_create, real_close = LocalProvider.create, LocalProvider.close

    async def create(self: LocalProvider, spec):
        seed.cancel()
        await anyio.sleep(0)  # where an unshielded create is cancelled with the seed
        handle = await real_create(self, spec)
        created.append(handle)
        return handle

    async def close(self: LocalProvider, handle) -> None:
        await real_close(self, handle)
        closed.append(handle)

    monkeypatch.setattr(LocalProvider, "create", create)
    monkeypatch.setattr(LocalProvider, "close", close)
    with caplog.at_level(logging.INFO, logger=sandbox_lending.__name__), seed:
        await lender.lend("session", TASK)

    assert len(created) == 1 and closed == created
    assert lender.get("session") is None
    assert "resources session session: its seed was cancelled while it started" in caplog.text


def _lending_records(caplog) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == sandbox_lending.__name__]


async def test_a_start_that_hangs_ends_at_the_start_time_limit_and_lends_nothing(
    workdir, monkeypatch, stopped, caplog
) -> None:
    config = SandboxConfig(metadata={"team": "gym"})
    lender = LentSandboxes("sandbox", config, image="task-image", workdir=str(workdir), start_timeout_s=0.05)

    async def create(self: LocalProvider, spec):
        await asyncio.Event().wait()  # a provider's create that never returns

    monkeypatch.setattr(LocalProvider, "create", create)
    with caplog.at_level(logging.ERROR, logger=sandbox_lending.__name__), pytest.raises(TimeoutError):
        await lender.lend("session", TASK)

    # The create was cut before the provider returned the sandbox's id, so the provider has nothing to close and the
    # stop cannot reach what it created: the log names the session and the task, and what a reaper finds it by.
    assert stopped == [] and lender.get("session") is None
    (cut,) = _lending_records(caplog)
    message = cut.getMessage()
    assert cut.levelno == logging.ERROR
    assert f"resources session session (task {TASK.task_id} of taskset lending:test)" in message
    assert "within start_timeout_s (0.05 s)" in message and "the local provider's create was cut" in message
    assert f"by image task-image and labels {{'team': 'gym', 'task_id': '{'t' * 63}'}}" in message


async def test_a_start_cut_after_its_create_returned_stops_the_sandbox_it_knows(workdir, monkeypatch, caplog) -> None:
    # The provider returned the sandbox's id before the limit cut the start, so the stop reaches the sandbox, and no
    # reaper is asked for.
    lender = LentSandboxes("sandbox", SandboxConfig(), image=None, workdir=str(workdir), start_timeout_s=0.05)
    closed: list[object] = []
    real_close = LocalProvider.close

    async def upload_file(self: LocalProvider, handle, source_path, target_path) -> None:
        await asyncio.Event().wait()  # a file delivery that never ends

    async def close(self: LocalProvider, handle) -> None:
        await real_close(self, handle)
        closed.append(handle)

    monkeypatch.setattr(LocalProvider, "upload_file", upload_file)
    monkeypatch.setattr(LocalProvider, "close", close)
    with caplog.at_level(logging.ERROR, logger=sandbox_lending.__name__), pytest.raises(TimeoutError):
        await lender.lend("session", TASK, files={str(workdir / "0.png"): b"png"})

    assert len(closed) == 1 and lender.get("session") is None
    assert _lending_records(caplog) == []


async def test_release_all_waits_for_a_lend_still_starting_and_lends_nothing_after(workdir, monkeypatch) -> None:
    lender = _lender(workdir)
    creating, go_on = asyncio.Event(), asyncio.Event()
    closed: list[object] = []
    real_create, real_close = LocalProvider.create, LocalProvider.close

    async def create(self: LocalProvider, spec):
        creating.set()
        await go_on.wait()
        return await real_create(self, spec)

    async def close(self: LocalProvider, handle) -> None:
        await real_close(self, handle)
        closed.append(handle)

    monkeypatch.setattr(LocalProvider, "create", create)
    monkeypatch.setattr(LocalProvider, "close", close)
    seed = asyncio.ensure_future(lender.lend("starting", TASK))
    await creating.wait()
    release = asyncio.ensure_future(lender.release_all(timeout_s=5))
    await asyncio.sleep(0)
    go_on.set()

    assert await release == {"lent": [], "failed_seeds": [], "starting": []}
    # The lend that was starting stopped its own sandbox: release_all would not have found it lent.
    with pytest.raises(HTTPException) as refused:
        await seed
    assert refused.value.status_code == 503
    assert len(closed) == 1 and lender.get("starting") is None
    with pytest.raises(HTTPException):
        await lender.lend("later", TASK)


async def test_release_all_cuts_its_stops_at_its_time_limit_and_reports_what_may_still_run(
    workdir, started, monkeypatch, caplog
) -> None:
    lender = _lender(workdir)
    await lender.lend("hangs", TASK)

    async def stop(self: AsyncSandbox) -> None:
        await asyncio.Event().wait()  # a provider's delete that never returns

    monkeypatch.setattr(AsyncSandbox, "stop", stop)
    begun = time.monotonic()
    with caplog.at_level(logging.ERROR, logger=sandbox_lending.__name__):
        left = await lender.release_all(timeout_s=0.05)

    # Cut at its own deadline, not at the stop's (STOP_TIMEOUT_S): a server's exit cannot wait for that.
    assert time.monotonic() - begun < 5
    assert left == {"lent": ["hangs"], "failed_seeds": [], "starting": []}
    assert "a reaper must stop them" in caplog.text and "['hangs']" in caplog.text


async def test_release_all_stops_the_lent_sandboxes_while_a_lend_is_still_starting(
    workdir, stopped, monkeypatch
) -> None:
    # A start that takes longer than the shutdown's time limit must not hold the stops of the sandboxes already lent:
    # those would then run until their TTL.
    lender = _lender(workdir, start_timeout_s=60)
    await lender.lend("lent", TASK)
    creating, go_on = asyncio.Event(), asyncio.Event()
    real_create = LocalProvider.create

    async def create(self: LocalProvider, spec):
        creating.set()
        await go_on.wait()
        return await real_create(self, spec)

    monkeypatch.setattr(LocalProvider, "create", create)
    seed = asyncio.ensure_future(lender.lend("starting", TASK))
    await creating.wait()

    left = await asyncio.wait_for(lender.release_all(timeout_s=0.05), 5)

    assert len(stopped) == 1 and left == {"lent": [], "failed_seeds": [], "starting": ["starting"]}
    go_on.set()
    # The lend that was starting stops its own sandbox once its start returns.
    with pytest.raises(HTTPException):
        await seed
    assert len(stopped) == 2


@pytest.mark.parametrize("stop_fails", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
async def test_delegated_verification_stops_only_its_own_group_and_strips_caller_access(
    cancel: bool, stop_fails: bool
) -> None:
    config = sandbox_lending.DelegatedVerifierSandboxConfig(
        provider="private", targets={"math"}, image="math-verifier", ttl_s=60
    )
    owner = MagicMock(spec=sandbox_lending.OwnedSandboxes)
    owner.access.return_value = sandbox_lending.SandboxAccess(
        connection=sandbox_lending.DirectSandboxConnection(provider_config_ref="private", descriptor={"id": "fresh"}),
        workdir="/tmp",
    )
    if stop_fails:
        # The sandbox is left to its ttl_s; the failed stop must not replace the grade or the error above it.
        owner.stop.side_effect = RuntimeError("stop failed")
    owner_for = MagicMock(return_value=owner)
    incoming = {"question": "two plus two", "ng_sandbox_access": {"id": "caller-owned"}}
    async with sandbox_lending.delegated_verify_body("mcqa", incoming, config=config, owner_for=owner_for) as plain:
        assert plain == {"question": "two plus two"}
    owner_for.assert_not_called()

    async def grade() -> None:
        async with sandbox_lending.delegated_verify_body("math", incoming, config=config, owner_for=owner_for) as body:
            assert body["ng_sandbox_access"]["connection"]["descriptor"] == {"id": "fresh"}
            if cancel:
                raise asyncio.CancelledError
            raise ConnectionError("lost verify reply")

    for _ in range(2):
        with pytest.raises(asyncio.CancelledError if cancel else ConnectionError):
            await grade()
    async with sandbox_lending.delegated_verify_body("math", incoming, config=config, owner_for=owner_for):
        pass  # A grade that finished stays finished.
    keys = [call.args[0] for call in owner.create.await_args_list]
    assert len(set(keys)) == 3
    assert keys == [call.args[0] for call in owner.stop.await_args_list]
    assert config.network == "no_network" and incoming["ng_sandbox_access"] == {"id": "caller-owned"}


@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [
        (422, b'{"detail": "The verifier image cannot run the check\'s runtime"}', "cannot run the check's runtime"),
        (422, b'{"detail": [{"loc": ["body", "ng_sandbox_access"]}]}', "ng_sandbox_access"),
        (404, b"not json", "not json"),
        (503, b'{"detail": "busy"}', None),
        (429, b'{"detail": "slow down"}', None),
    ],
    ids=["refusal", "listed-detail", "non-json", "outage", "rate-limited"],
)
async def test_a_downstream_graders_refusal_fails_the_request_with_its_reason(
    monkeypatch: pytest.MonkeyPatch, status: int, body: bytes, reason: str | None
) -> None:
    failure = ClientResponseError(request_info=MagicMock(), history=(), status=status, message="Not Found")
    failure.response_content = body
    monkeypatch.setattr(sandbox_lending, "raise_for_status", AsyncMock(side_effect=failure))

    if reason is None:
        # An outage stays the original error, which the caller retries.
        with pytest.raises(ClientResponseError):
            await sandbox_lending.raise_for_delegated_verify(MagicMock(), grader="math")
        return
    # Every retry would repeat a refusal, so the caller fails with the grader's status and reason.
    with pytest.raises(HTTPException) as raised:
        await sandbox_lending.raise_for_delegated_verify(MagicMock(), grader="math")
    assert raised.value.status_code == status
    assert "'math' refused the request" in raised.value.detail and reason in raised.value.detail
