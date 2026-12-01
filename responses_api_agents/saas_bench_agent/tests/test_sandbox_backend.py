# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planning, app transport and ownership checks without a hosted service."""

import asyncio
import hashlib
import json
import shlex
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from aiohttp import WSMsgType, web

from nemo_gym.client import get_global_aiohttp_client
from nemo_gym.sandbox import SandboxEndpoint
from responses_api_agents.saas_bench_agent.sandbox_plan import IMAGE_REVISION, _docker_run, app_plan, read_images
from responses_api_agents.saas_bench_agent.sandbox_proxy import AppProxy
from responses_api_agents.saas_bench_agent.sandbox_slot import OpenSandboxSlot, provider_configuration


ROOT = Path(__file__).resolve().parents[1] / "benchmark_v11"
REGISTRY = ROOT / "saas_bench/apps.yaml"
APPS = yaml.safe_load(REGISTRY.read_text())["apps"]


@pytest.fixture
def images():
    aliases = set()
    for app in APPS.values():
        if app.get("start_type") == "compose":
            aliases.update(
                service["image"]
                for service in yaml.safe_load((ROOT / app["compose_template_file"]).read_text())["services"].values()
            )
        else:
            # This inventory does not parse or execute the image's launch command.
            aliases.update(token for token in shlex.split(app["start"]) if token.endswith(":latest"))
    return {
        "benchmark_version": "v1.1",
        "registry_verified": True,
        "image_revision": IMAGE_REVISION,
        "platform": "linux/amd64",
        "registry_sha256": hashlib.sha256(REGISTRY.read_bytes()).hexdigest(),
        "images": {
            alias: {
                "uri": "registry.example/app@sha256:" + hashlib.sha256(alias.encode()).hexdigest(),
                "entrypoint": ["/entrypoint.sh"],
                "cmd": [],
                "environment": {"IMAGE_DEFAULT": "preserved"},
            }
            for alias in aliases
        },
    }


@pytest.mark.parametrize("app", sorted(APPS))
def test_all_23_registry_apps_compile_without_executing_a_container(app, images, monkeypatch):
    for key in list(__import__("os").environ):
        if key.lower().endswith("proxy"):
            monkeypatch.delenv(key)
    document = app_plan(
        root=ROOT,
        app=app,
        prefix="run_0_" + app,
        port=30000 + APPS[app]["app_index"],
        hostname="localhost",
        images=images,
    )
    assert document["services"]
    for service in document["services"].values():
        assert "@sha256:" in service["image"]
        assert service["entrypoint"] or service["command"]
        assert service["environment"]["IMAGE_DEFAULT"] == "preserved"


def test_compose_dependencies_and_database_identity_survive(images):
    plan = app_plan(root=ROOT, app="pretix", prefix="case_0_pretix", port=30007, hostname="localhost", images=images)
    main = plan["services"]["case_0_pretix"]
    assert main["depends_on"]["case_0_pretix-db"]["condition"] == "service_healthy"
    assert "host=case_0_pretix-db" in main["entrypoint"][-1]
    assert plan["services"]["case_0_pretix-db"]["volumes"][0]["source"] == "case_0_pretix-db-data"


def test_oci_manifest_rejects_mutable_images_wrong_registry_and_revision(images, tmp_path):
    path = tmp_path / "images.json"
    path.write_text(json.dumps(images))
    assert read_images(path, registry=REGISTRY)["platform"] == "linux/amd64"
    for key, value in [("image_revision", "wrong"), ("registry_sha256", "0" * 64)]:
        changed = {**images, key: value}
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            read_images(path, registry=REGISTRY)
    next(iter(images["images"].values()))["uri"] = "registry.example/app:latest"
    path.write_text(json.dumps(images))
    with pytest.raises(ValueError, match="digest"):
        read_images(path, registry=REGISTRY)


def test_unknown_docker_semantics_are_rejected_before_provisioning():
    with pytest.raises(ValueError, match="Unsupported Docker option"):
        _docker_run("docker run --privileged=true app:latest")
    parsed = _docker_run(
        "docker run -d --name episode -p 30000:80 -e KEY='value with spaces' --entrypoint /bin/sh app:latest -c 'exec run'"
    )
    assert parsed["command"] == ["-c", "exec run"]
    assert parsed["environment"] == {"KEY": "value with spaces"}
    assert parsed["ports"] == [{"published": 30000, "target": 80}]


def test_explicit_entrypoint_does_not_inherit_image_default_arguments(images):
    images["images"]["mw-roundcubemail:latest"]["cmd"] = ["image-default-must-not-run"]
    document = app_plan(
        root=ROOT, app="roundcubemail", prefix="owned_0_roundcubemail", port=30013, hostname="localhost", images=images
    )
    service = document["services"]["owned_0_roundcubemail"]
    assert service["entrypoint"] == ["/entrypoint-mw.sh"]
    assert service["command"] == []


def test_recipya_config_shell_replaces_the_image_serve_entrypoint(images):
    images["images"]["mw-recipya:latest"].update(entrypoint=["/app/recipya", "serve"], cmd=[], user="root:root")
    document = app_plan(
        root=ROOT, app="recipya", prefix="owned_0_recipya", port=30015, hostname="localhost", images=images
    )
    service = document["services"]["owned_0_recipya"]
    assert service["entrypoint"] == []
    assert service["command"][:2] == ["sh", "-c"]
    assert "exec /app/recipya serve" in service["command"][2]
    assert "user" not in service  # Preserve image USER; do not make it an exec override.


def test_provider_uses_service_architecture_and_memory_only_credentials(tmp_path):
    secret = tmp_path / "private.json"
    secret.write_text(json.dumps({"url": "https://sandbox.example", "api_key": "fixture-private-key"}))
    config = provider_configuration({"secret_file": str(secret), "episode_id": "1" * 40})["opensandbox"]
    assert config["connection"]["protocol"] == "https"
    assert config["connection"]["tls_verify"]
    assert config["operations"]["command_retries"] == 0
    assert config["create"]["renew_ttl_s"] > 300
    from nemo_gym.sandbox import create_provider

    provider = create_provider({"opensandbox": config})
    assert provider.name == "opensandbox"


async def _serve(app):
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]


@pytest.mark.asyncio
async def test_proxy_keeps_status_cookies_body_query_and_websockets_without_exposing_key():
    seen = []

    async def handler(request):
        seen.append((request.raw_path, await request.read(), request.headers.get("OPEN-SANDBOX-API-KEY")))
        if request.headers.get("Upgrade", "").lower() == "websocket":
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            async for message in socket:
                if message.type == WSMsgType.TEXT:
                    await socket.send_str("echo:" + message.data)
            return socket
        return web.Response(
            status=422,
            body=b"application validation failure",
            headers=[("Set-Cookie", "first=1"), ("Set-Cookie", "second=2"), ("OPEN-SANDBOX-API-KEY", "must-not-leak")],
        )

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    upstream, port = await _serve(app)
    proxy = AppProxy(SandboxEndpoint(f"http://127.0.0.1:{port}", {"OPEN-SANDBOX-API-KEY": "route-key"}), port=0)
    try:
        await proxy.start()
        site = next(iter(proxy._runner.sites))
        local = site._server.sockets[0].getsockname()[1]
        client = get_global_aiohttp_client()
        async with client.post(f"http://127.0.0.1:{local}/save?q=1", data=b"mutation") as response:
            assert response.status == 422
            assert await response.read() == b"application validation failure"
            assert len(response.headers.getall("Set-Cookie")) == 2
            assert "OPEN-SANDBOX-API-KEY" not in response.headers
        assert seen[0] == ("/save?q=1", b"mutation", "route-key")
        async with client.ws_connect(f"http://127.0.0.1:{local}/events") as socket:
            await socket.send_str("message")
            assert (await asyncio.wait_for(socket.receive(), 3)).data == "echo:message"
    finally:
        await proxy.stop()
        await upstream.cleanup()
        await get_global_aiohttp_client().close()


@pytest.mark.asyncio
async def test_verifier_exec_preserves_arguments_stdin_and_episode_ownership():
    slot = object.__new__(OpenSandboxSlot)
    slot.verifier_failures = []
    execute = AsyncMock(
        return_value=SimpleNamespace(return_code=0, stdout="requested state", stderr="", error_type=None)
    )
    slot.groups = {"siyuan": SimpleNamespace(services={"owned_0_siyuan": SimpleNamespace(exec=execute)})}
    result = await slot._docker(
        ["exec", "-i", "-u", "postgres", "owned_0_siyuan", "psql", "-c", "SELECT 'a b'"], stdin=b"SQL input"
    )
    assert result["stdout"] == "requested state"
    command = execute.call_args.args[0]
    assert "base64 -d" in command and "SELECT" in command
    assert execute.call_args.kwargs["user"] == "postgres"
    with pytest.raises(ValueError, match="outside its episode"):
        await slot._docker(["exec", "someone_else", "cat", "/state"])
    with pytest.raises(ValueError):
        await slot._docker(["run", "app:latest"])


@pytest.mark.asyncio
async def test_reader_transport_failure_masks_episode_even_if_grader_accepts_failed_subprocess(tmp_path):
    slot = object.__new__(OpenSandboxSlot)
    slot.output = tmp_path
    slot.proxies = []
    slot.verifier_failures = []
    execute = AsyncMock(return_value=SimpleNamespace(return_code=None, stdout=None, stderr=None, error_type="timeout"))
    stop = AsyncMock()
    slot.groups = {"siyuan": SimpleNamespace(services={"owned": SimpleNamespace(exec=execute)}, stop=stop)}
    result = await slot._docker(["exec", "owned", "cat", "/state"])
    assert result["return_code"] == 125
    with pytest.raises(RuntimeError, match="mask this episode"):
        await slot._stop()
    stop.assert_awaited_once()
    assert json.loads((tmp_path / "sandbox-transport-failures.json").read_text()) == {
        "proxy": [],
        "verifier": ["timeout"],
    }


@pytest.mark.asyncio
async def test_reader_process_exit_is_not_misclassified_as_provider_failure():
    slot = object.__new__(OpenSandboxSlot)
    slot.verifier_failures = []
    execute = AsyncMock(
        return_value=SimpleNamespace(return_code=1, stdout="", stderr="no matching row", error_type=None)
    )
    slot.groups = {"siyuan": SimpleNamespace(services={"owned": SimpleNamespace(exec=execute)})}
    result = await slot._docker(["exec", "owned", "query-state"])
    assert result["return_code"] == 1
    assert slot.verifier_failures == []


@pytest.mark.asyncio
async def test_cleanup_deletes_only_its_exact_episode_including_volume_helpers(tmp_path):
    from responses_api_agents.saas_bench_agent.sandbox_cleanup import cleanup

    episode = "a" * 40
    owned = {"nemo-gym.nvidia.com/run": episode, "nemo-gym.nvidia.com/workload": "saas-v11-opensandbox"}
    inventory = {
        "ours-main": dict(owned),
        "ours-volume-helper": dict(owned),
        "other-run": {**owned, "nemo-gym.nvidia.com/run": "b" * 40},
        "other-workload": {**owned, "nemo-gym.nvidia.com/workload": "someone-else"},
    }
    removed = []

    async def listed(request):
        assert request.headers["OPEN-SANDBOX-API-KEY"] == "fixture-key"
        return web.json_response(
            {
                "items": [{"id": key, "metadata": value} for key, value in inventory.items()],
                "pagination": {"hasNextPage": False},
            }
        )

    async def deleted(request):
        identity = request.match_info["identity"]
        removed.append(identity)
        del inventory[identity]
        return web.Response(status=204)

    app = web.Application()
    app.router.add_get("/v1/sandboxes", listed)
    app.router.add_delete("/v1/sandboxes/{identity}", deleted)
    runner, port = await _serve(app)
    secret = tmp_path / "secret.json"
    secret.write_text(json.dumps({"url": f"http://127.0.0.1:{port}", "api_key": "fixture-key"}))
    try:
        result = await cleanup({"secret_file": str(secret), "episode_id": episode})
        assert result["confirmed"] is True
        assert set(removed) == {"ours-main", "ours-volume-helper"}
        assert set(inventory) == {"other-run", "other-workload"}
    finally:
        await runner.cleanup()
        await get_global_aiohttp_client().close()


def test_browser_slot_client_imports_without_gym_or_sandbox_dependencies():
    root = Path(__file__).resolve().parents[3]
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import responses_api_agents.saas_bench_agent.sandbox_slot_proxy; "
        "assert 'nemo_gym' not in sys.modules and 'opensandbox' not in sys.modules"
    )
    subprocess.run([sys.executable, "-S", "-B", "-c", script, str(root)], check=True)


def test_slot_client_uses_controller_interpreter_environment_and_real_local_ipc(tmp_path, monkeypatch):
    from responses_api_agents.saas_bench_agent.sandbox_slot_proxy import OpenSandboxSlotProxy

    executable = tmp_path / "fixture-controller-python"
    executable.write_text(
        "#!"
        + sys.executable
        + "\n"
        + """
import json, os, socket, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[-1]).read_text())
Path(spec["settings"]["output"], "controller-environment.json").write_text(json.dumps({
    "pythonpath": os.environ.get("PYTHONPATH"), "leaked": "DO_NOT_FORWARD_TEST_SECRET" in os.environ}))
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
    server.bind(spec["socket"])
    server.listen()
    while True:
        client, _ = server.accept()
        with client, client.makefile("rb") as reader:
            value = json.loads(reader.readline())
            response = {"ok": True, "verifier_socket": "fixture-verifier-socket"}
            client.sendall((json.dumps(response)+"\\n").encode())
        if value["operation"] == "stop":
            break
"""
    )
    executable.chmod(0o700)
    monkeypatch.setenv("DO_NOT_FORWARD_TEST_SECRET", "fixture-secret")
    settings = {
        "output": str(tmp_path),
        "rpc_dir": "/tmp",
        "episode_id": uuid.uuid4().hex + "01234567",
        "controller_python": str(executable),
        "controller_environment": {"PATH": "/usr/bin:/bin"},
        "timeout_s": 5,
    }
    slot = OpenSandboxSlotProxy({"siyuan": {"app_index": 18}}, 2, settings=settings, prefix="case")
    try:
        slot.start_apps(["siyuan"])
        assert slot.get_port_map(["siyuan"]) == {"siyuan": 30098}
        assert slot.get_container_name("siyuan") == "case_2_siyuan"
        environment = json.loads((tmp_path / "controller-environment.json").read_text())
        assert environment["leaked"] is False
        assert environment["pythonpath"] == str(Path(__file__).resolve().parents[3])
    finally:
        slot.stop_apps(["siyuan"])
    assert slot._process.returncode == 0
    assert not slot.path.exists()
