# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Compose collection on a provider whose sandboxes cannot reach each other: services as sidecars of one sandbox."""

import asyncio
import json
import re
from unittest.mock import AsyncMock

import pytest

from nemo_gym.sandbox.adapters.docker_compose import SIDECAR_COMMAND_TIMEOUT_S, AsyncSandboxCompose
from nemo_gym.sandbox.providers.base import SandboxHandle, SandboxSpec
from tests.unit_tests.sandbox.test_docker_compose import ShellProvider, make_compose


pytestmark = pytest.mark.sandbox


class SidecarProvider(ShellProvider):
    """One sandbox with sidecars and no networking between sandboxes; commands run as local subprocesses.

    A handle's ``raw`` is None for the sandbox itself and names one container otherwise: a sidecar, or ``""`` for
    the main container.
    """

    # None takes the inherited methods out of the provider's protocols.
    validate_networking = None
    network_address = None

    def __init__(self):
        super().__init__()
        self.execs = []
        self.uploads = []
        self.hosts = {}
        self.stopped_containers = []

    async def exec(self, handle, command, *, cwd=None, env=None, timeout_s=None, user=None):
        self.execs.append((handle.raw, command, timeout_s))
        sidecar_env = next((s.env for s in self.created[0].sidecars if s.name == handle.raw), {})
        return await super().exec(
            handle, command, cwd=cwd, env={**sidecar_env, **(env or {})}, timeout_s=timeout_s, user=user
        )

    async def upload_file(self, handle, source_path, target_path):
        self.uploads.append((handle.raw, target_path))
        await super().upload_file(handle, source_path, target_path)

    async def sidecar_exec(self, handle, sidecar, argv, *, timeout_s, on_stdout=None):
        raise AssertionError("Compose services run through their own handles")

    async def download_sidecar_file(self, handle, sidecar, source_path, target_path):
        raise AssertionError("Compose services run through their own handles")

    def sidecar_host(self, handle, sidecar):
        return "127.0.0.1"

    def container_handle(self, handle, sidecar):
        return SandboxHandle(handle.sandbox_id, self.name, sidecar or "")

    async def set_hosts(self, handle, hosts):
        self.hosts[handle.raw] = dict(hosts)

    async def serialize_handle(self, handle, *, scope=None):
        return {"sandbox_id": handle.sandbox_id, "container": handle.raw}

    async def connect(self, descriptor):
        return SandboxHandle(descriptor["sandbox_id"], self.name, descriptor["container"])

    async def close(self, handle):
        if handle.raw is None:
            await super().close(handle)
        else:
            self.stopped_containers.append(handle.raw)


async def test_services_run_as_sidecars_of_one_sandbox(tmp_path):
    ready = tmp_path / "ready"
    document = {
        "services": {
            "main": {
                "image": "app:1",
                "command": ["sh", "-c", f'printf "%s" "$WHO" > {tmp_path}/main; sleep 1'],
                "environment": {"WHO": "app"},
                "expose": [8000],
                "depends_on": {"db_1": {"condition": "service_healthy"}},
            },
            "db_1": {
                "image": "db:2",
                "command": ["sh", "-c", f'printf "%s" "$WHO" > {tmp_path}/db; touch {ready}; sleep 1'],
                "environment": {"WHO": "database"},
                "expose": [5432],
                "healthcheck": {"test": ["CMD", "test", "-f", str(ready)], "interval": "20ms", "retries": 30},
            },
        }
    }
    provider = SidecarProvider()
    specs = {"main": SandboxSpec(ttl_s=1234, metadata={"owner": "test"}), "db_1": SandboxSpec(ttl_s=99)}
    async with make_compose(provider, document, service_specs=specs, poll_interval_s=0.01) as group:
        (spec,) = provider.created
        assert (spec.image, spec.ttl_s, spec.entrypoint, spec.ports) == ("app:1", 1234, None, (8000, 5432))
        assert spec.metadata["owner"] == "test"
        assert [(s.name, s.image, s.env) for s in spec.sidecars] == [("db-1", "db:2", {"WHO": "database"})]
        # Each service is a sandbox object of its own on the one sandbox, and runs in its own container's environment.
        assert {name: sandbox.sandbox_id for name, sandbox in group.services.items()} == {"main": "1", "db_1": "1"}
        assert (tmp_path / "db").read_text() == "database"
        for _ in range(500):
            if (tmp_path / "main").exists() and (tmp_path / "main").read_text():
                break
            await asyncio.sleep(0.01)
        assert (tmp_path / "main").read_text() == "app"
        # Service names resolve to the loopback address in both containers.
        names = {"main": "127.0.0.1", "db_1": "127.0.0.1"}
        assert provider.hosts == {"": names, "db-1": names}
        # A service's command gets a limit no sandbox outlives, not the provider's default command limit.
        service_commands = [(raw, timeout) for raw, command, timeout in provider.execs if "/run.sh >" in command]
        assert service_commands == [("db-1", SIDECAR_COMMAND_TIMEOUT_S), ("", SIDECAR_COMMAND_TIMEOUT_S)]
    # The collection stops its one sandbox, not each container before it.
    assert (provider.closed, provider.stopped_containers) == (["1"], [])


async def test_stopping_one_sidecar_service_leaves_the_sandbox_and_the_other_services_running(tmp_path):
    """A caller that stops the main service before it reads the other services' files still reaches them."""
    provider = SidecarProvider()
    document = {
        "services": {
            "main": {"image": "app", "command": ["sleep", "1"]},
            "db": {"image": "db", "command": ["sleep", "1"]},
        }
    }
    async with make_compose(provider, document, poll_interval_s=0.01) as group:
        await group.services["main"].stop()
        assert (provider.stopped_containers, provider.closed) == ([""], [])
        marker = tmp_path / "marker"
        assert (await group.services["db"].exec(f"touch {marker}")).return_code == 0
        assert marker.exists()
    assert (provider.stopped_containers, provider.closed) == ([""], ["1"])


async def test_sidecar_services_cannot_declare_the_same_port():
    provider = SidecarProvider()
    group = make_compose(
        provider,
        {"services": {"web": {"image": "web", "expose": [8080]}, "api": {"image": "api", "expose": [8080]}}},
        default_command=["sleep", "1"],
    )
    with pytest.raises(ValueError, match="'web' and 'api' both declare port 8080"):
        await group.start()
    assert provider.created == []


async def test_sidecar_services_reject_conflicting_addresses_in_the_shared_hosts_file():
    provider = SidecarProvider()
    document = {
        "services": {
            "web": {"image": "web", "extra_hosts": {"API": "192.0.2.1"}},
            "db": {"image": "db", "extra_hosts": {"api": "192.0.2.2"}},
        }
    }
    group = make_compose(provider, document, default_command=["sleep", "1"])
    with pytest.raises(ValueError, match="Conflicting addresses for shared hostname"):
        await group.start()
    assert provider.created == []


async def test_sidecar_services_cannot_run_on_another_provider():
    provider = SidecarProvider()
    group = make_compose(
        provider,
        {"services": {"main": {"image": "app"}, "gpu": {"image": "gpu"}}},
        default_command=["sleep", "1"],
        service_providers={"gpu": ShellProvider()},
    )
    with pytest.raises(NotImplementedError, match="cannot run on another provider"):
        await group.start()
    assert provider.created == []


async def test_a_service_in_another_services_network_namespace_needs_no_forwarding():
    """``network_mode: service:<name>`` asks for the target's network namespace, which sidecars already share: the
    provider offers no port forwarding and the target declares no port."""
    provider = SidecarProvider()
    document = {
        "services": {
            "app": {"image": "app", "command": ["sleep", "1"]},
            "probe": {"image": "probe", "command": ["sleep", "1"], "network_mode": "service:app"},
        }
    }
    async with make_compose(provider, document, poll_interval_s=0.01) as group:
        assert set(group.services) == {"app", "probe"}
        assert not any(name.endswith(":forwarding") for name in group._processes)
        # Without a `main` service, the document's first one runs in the sandbox's main container.
        assert [s.name for s in provider.created[0].sidecars] == ["probe"]


async def test_a_sidecar_services_command_keeps_its_limit_when_the_sandbox_has_no_ttl():
    """A spec without ``ttl_s`` must not leave the command to a provider's default command timeout."""
    provider = SidecarProvider()
    document = {"services": {"main": {"image": "app"}, "db": {"image": "db"}}}
    specs = {"main": SandboxSpec()}
    group = make_compose(provider, document, default_command=["sleep", "1"], service_specs=specs, poll_interval_s=0.01)
    async with group:
        assert provider.created[0].ttl_s is None
        limits = [timeout for _, command, timeout in provider.execs if "/run.sh >" in command]
        assert limits == [SIDECAR_COMMAND_TIMEOUT_S, SIDECAR_COMMAND_TIMEOUT_S]


@pytest.mark.parametrize(
    "services, sidecars, message",
    [
        (
            ["main", "api_db", "api-db"],
            [],
            "Service 'api-db' would run as sidecar 'api-db', the name of service 'api_db'",
        ),
        (["main", "Api", "api"], [], "Service 'api' would run as sidecar 'api', the name of service 'Api'"),
        (
            ["main", "model"],
            [{"name": "model", "image": "model:1"}],
            "Service 'model' would run as sidecar 'model', the name of a sidecar in the spec of service 'main'",
        ),
    ],
)
async def test_sidecar_services_cannot_take_the_same_container_name(services, sidecars, message):
    provider = SidecarProvider()
    group = make_compose(
        provider,
        {"services": {name: {"image": "image"} for name in services}},
        default_command=["sleep", "1"],
        service_specs={"main": SandboxSpec(sidecars=sidecars)},
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        await group.start()
    assert provider.created == []


@pytest.mark.parametrize(
    "db, failing_hosts, message",
    [
        ({"command": ["sh", "-c", "exit 3"]}, False, "Compose service 'db' exited (3)"),
        ({"command": ["sleep", "5"]}, False, "Compose service 'db' unhealthy"),
        ({"command": ["sleep", "5"]}, True, "hosts file is read-only"),
    ],
    ids=["service exits early", "healthcheck fails", "hosts cannot be set"],
)
async def test_a_sidecar_collection_that_fails_to_start_stops_its_one_sandbox(db, failing_hosts, message):
    provider = SidecarProvider()
    if failing_hosts:
        provider.set_hosts = AsyncMock(side_effect=RuntimeError("hosts file is read-only"))
    healthcheck = {"test": ["CMD", "false"], "interval": "10ms", "retries": 3}
    document = {
        "services": {
            "main": {
                "image": "app",
                "command": ["sleep", "5"],
                "depends_on": {"db": {"condition": "service_healthy"}},
            },
            "db": {"image": "db", "healthcheck": healthcheck, **db},
        }
    }
    with pytest.raises(RuntimeError, match=re.escape(message)):
        await make_compose(provider, document, poll_interval_s=0.01).start()
    assert (len(provider.created), provider.closed, provider.stopped_containers) == (1, ["1"], [])


async def test_cancelling_a_sidecar_collections_start_stops_its_one_sandbox():
    provider = SidecarProvider()
    document = {
        "services": {
            "main": {
                "image": "app",
                "command": ["sleep", "5"],
                "depends_on": {"db": {"condition": "service_healthy"}},
            },
            "db": {
                "image": "db",
                "command": ["sleep", "5"],
                "healthcheck": {"test": ["CMD", "false"], "interval": "10ms", "retries": 100000},
            },
        }
    }
    start = asyncio.create_task(make_compose(provider, document, poll_interval_s=0.01).start())
    # The cancellation arrives while the start waits for a service that never turns healthy.
    while not any(command == "false" for _, command, _ in provider.execs):
        await asyncio.sleep(0.01)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    assert (len(provider.created), provider.closed, provider.stopped_containers) == (1, ["1"], [])


async def test_a_failed_stop_of_a_sidecar_collection_keeps_the_provider_open_for_the_retry():
    provider = SidecarProvider()
    provider.aclose = AsyncMock()
    document = {"services": {"main": {"image": "app"}, "db": {"image": "db"}}}
    group = make_compose(provider, document, default_command=["sleep", "1"], poll_interval_s=0.01)
    await group.start()
    close = provider.close
    provider.close = AsyncMock(side_effect=RuntimeError("shutdown failed"))
    with pytest.raises(ExceptionGroup, match="Compose cleanup failed"):
        await group.stop()
    # A closed provider could not reach the sandbox again, which would leave it up until its TTL.
    provider.aclose.assert_not_awaited()
    provider.close = close
    await group.stop()
    assert provider.closed == ["1"]
    provider.aclose.assert_awaited_once()


async def test_sidecar_service_keeps_its_own_files_workdir_and_user(tmp_path):
    workdir = tmp_path / "work"
    seeded = tmp_path / "seeded.txt"
    provider = SidecarProvider()
    document = {
        "services": {
            "main": {"image": "app", "command": ["sleep", "1"]},
            "helper": {"image": "helper", "command": ["sleep", "1"], "working_dir": str(workdir)},
        }
    }
    specs = {"helper": SandboxSpec(files={str(seeded): "from the spec"}, user="root")}
    async with make_compose(provider, document, service_specs=specs, poll_interval_s=0.01) as group:
        helper = group.services["helper"]
        assert (helper.default_workdir, helper.default_user) == (str(workdir), "root")
        assert workdir.is_dir()
        assert seeded.read_text() == "from the spec"
        assert ("helper", str(seeded)) in provider.uploads


async def test_sidecar_collection_reconnects_each_service_to_its_container(tmp_path):
    provider = SidecarProvider()
    document = {
        "services": {
            "main": {"image": "app", "command": ["sleep", "1"], "expose": [8000]},
            "db": {"image": "db", "command": ["sleep", "1"]},
        }
    }
    specs = {"main": SandboxSpec(sidecars=[{"name": "tools", "image": "tools", "ports": [8080]}])}
    async with make_compose(provider, document, service_specs=specs, poll_interval_s=0.01) as group:
        assert group.services["main"].sidecar("tools").url() == "http://127.0.0.1:8080"
        descriptor = json.loads(json.dumps(await group.serialize()))
        assert descriptor["services"]["db"]["container"] == "db"
        assert descriptor["services"]["main"]["container"] == ""

        connected = await AsyncSandboxCompose.connect(descriptor, provider=provider)
        assert connected.services["main"].sidecar("tools").url() == "http://127.0.0.1:8080"
        marker = tmp_path / "marker"
        await connected.services["db"].exec(f"touch {marker}")
        assert marker.exists()
        assert provider.execs[-1][0] == "db"
        # The borrower's stop ends each container's processes; the sandbox is the creator's to stop.
        provider.aclose = AsyncMock()
        await connected.stop()
        assert (provider.stopped_containers, provider.closed) == (["db", ""], [])
    assert provider.closed == ["1"]
