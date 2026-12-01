# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Episode-owned OpenSandbox apps behind the benchmark's SlotManager interface."""

import asyncio
import base64
import json
import os
import shlex
import socketserver
import threading
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from nemo_gym.client import get_global_aiohttp_client
from nemo_gym.sandbox import AsyncSandboxCompose, SandboxSpec, create_provider
from responses_api_agents.saas_bench_agent.sandbox_plan import app_plan, read_images
from responses_api_agents.saas_bench_agent.sandbox_proxy import AppProxy


def provider_configuration(settings: dict) -> dict:
    """Load the API key in memory; never serialize it into an episode artifact."""
    secret = json.loads(Path(settings["secret_file"]).read_text())
    parsed = urlsplit(secret["url"])
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.path not in {"", "/"}:
        raise ValueError("OpenSandbox URL must be an HTTP(S) service origin")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("OpenSandbox URL must not embed credentials or query parameters")
    return {
        "opensandbox": {
            "connection": {
                "domain": parsed.netloc,
                "protocol": parsed.scheme,
                "api_key": secret["api_key"],
                "tls_verify": settings.get("tls_verify", True),
                "use_server_proxy": True,
                "transport_backend": "aiohttp",
                "request_timeout_s": 60,
            },
            "networking": {"enabled": True},
            "create": {
                "fail_fast_on_pending": True,
                "renew_interval_s": 60,
                "renew_ttl_s": max(300, settings.get("ready_timeout_s", 300) + 120),
                "renew_timeout_s": 20,
            },
            "shared_storage": settings.get("shared_storage", {}),
            "operations": {"command_retries": 0, "background_exec": True, "background_poll_interval_s": 2},
            "attribution": {"run": settings["episode_id"], "workload": "saas-v11-opensandbox"},
        }
    }


class OpenSandboxSlot:
    """Run app workloads remotely; keep model calls and browser execution in the worker.

    The background loop keeps remote commands, local HTTP/WebSocket proxies and
    verifier exec requests alive while the benchmark runs its own asyncio loop.
    """

    def __init__(self, apps: dict, slot_id: int, *, settings: dict, prefix: str) -> None:
        self.apps, self.slot_id, self.settings, self.prefix = apps, slot_id, settings, prefix
        self.root = Path(settings["source_root"]).resolve(strict=True)
        self.output = Path(settings["output"]).resolve(strict=True)
        self.images = read_images(Path(settings["image_manifest"]), registry=self.root / "saas_bench/apps.yaml")
        self.groups: dict[str, AsyncSandboxCompose] = {}
        self.proxies: list[AppProxy] = []
        self.verifier_failures: list[str] = []
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._rpc = None
        self._rpc_thread = None
        self._closed = False

    def _submit(self, operation):
        future = asyncio.run_coroutine_threadsafe(operation, self._loop)
        try:
            return future.result(self.settings["timeout_s"] + 180)
        except BaseException:
            future.cancel()
            raise

    def get_port(self, app: str) -> int:
        return 30000 + self.slot_id * 40 + int(self.apps[app]["app_index"])

    def get_container_name(self, app: str) -> str:
        return f"{self.prefix}_{self.slot_id}_{app}"

    def get_port_map(self, apps: list[str]) -> dict[str, int]:
        return {app: self.get_port(app) for app in apps}

    def get_pg_port(self, app: str) -> int | None:
        offset = self.apps[app].get("pg_port_offset")
        return self.get_port(app) + int(offset) if offset is not None else None

    def start_apps(self, apps: list[str], hostname: str = "localhost") -> None:
        if hostname not in {"localhost", "127.0.0.1"}:
            raise ValueError("OpenSandbox app proxies bind only episode-local loopback origins")
        self._submit(self._start(apps, hostname))
        self._start_rpc()

    async def _start(self, apps: list[str], hostname: str) -> None:
        try:
            for app in apps:
                document = app_plan(
                    root=self.root,
                    app=app,
                    prefix=self.get_container_name(app),
                    port=self.get_port(app),
                    hostname=hostname,
                    images=self.images,
                )
                plan_path = self.output / ("sandbox-plan-" + app + ".yaml")
                plan_path.write_text(yaml.safe_dump(document))
                spec = SandboxSpec(
                    ttl_s=self.settings["ttl_s"],
                    ready_timeout_s=self.settings["ready_timeout_s"],
                    metadata={"saas-episode": self.settings["episode_id"]},
                    resources=self.settings["resources"],
                    provider_options={
                        "platform": dict(zip(("os", "arch"), self.images["platform"].split("/"), strict=True))
                    },
                )
                group = AsyncSandboxCompose(
                    create_provider(provider_configuration(self.settings)),
                    plan_path,
                    platform=self.images["platform"],
                    timeout_s=self.settings["timeout_s"],
                    service_specs={name: spec for name in document["services"]},
                    volume_init_image=self.images.get("volume_init_image")
                    or next(iter(self.images["images"].values()))["uri"],
                )
                self.groups[app] = group
                await group.start()
                self._save_state()
                for name, service in document["services"].items():
                    for port in service.get("ports", []):
                        endpoint = await group.services[name].endpoint(int(port["target"]))
                        proxy = AppProxy(
                            endpoint, port=int(port["published"]), tls_verify=self.settings.get("tls_verify", True)
                        )
                        self.proxies.append(proxy)
                        await proxy.start()
                await self._wait_app(app, hostname)
                # Startup may observe a listener before its app accepts HTTP.
                # Only faults after readiness can affect a model's episode.
                for proxy in self.proxies:
                    proxy.failures.clear()
        except BaseException:
            await self._stop()
            raise

    async def _wait_app(self, app: str, hostname: str) -> None:
        config = self.apps[app]
        paths = [config.get("health_path", "/"), *config.get("extra_health_paths", [])]
        from nemo_gym.client import request

        consecutive = 0
        bad_markers = config.get("ready_not_contains", [])
        good_markers = config.get("ready_contains", [])
        bad_markers = [bad_markers] if isinstance(bad_markers, str) else bad_markers
        good_markers = [good_markers] if isinstance(good_markers, str) else good_markers
        async with asyncio.timeout(int(config.get("startup_wait", 300))):
            while True:
                ready = True
                for path in paths:
                    try:
                        response = await request(
                            "GET",
                            f"http://{hostname}:{self.get_port(app)}{path}",
                            _max_num_tries=1,
                            _max_connection_retries=0,
                        )
                        try:
                            text = await response.text(errors="replace")
                            ready = ready and response.status in {200, 301, 302, 303, 401, 403}
                            ready = ready and not any(v in text for v in config.get("health_bad_markers", []))
                            ready = ready and all(v in text for v in config.get("health_required_markers", []))
                            ready = ready and not any(v in text for v in bad_markers)
                            ready = ready and all(v in text for v in good_markers)
                        finally:
                            response.release()
                    except (OSError, TimeoutError):
                        ready = False
                consecutive = consecutive + 1 if ready else 0
                if consecutive >= int(config.get("ready_consecutive", 1)):
                    return
                await asyncio.sleep(2)

    def _save_state(self) -> None:
        value = {
            "episode_id": self.settings["episode_id"],
            "sandboxes": [
                {"app": app, "service": name, "sandbox_id": sandbox.sandbox_id}
                for app, group in self.groups.items()
                for name, sandbox in group.services.items()
                if sandbox.sandbox_id
            ],
        }
        path = self.output / "sandbox-state.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)

    def _start_rpc(self) -> None:
        owner = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                try:
                    value = json.loads(self.rfile.readline(2 * 1024 * 1024))
                    stdin = base64.b64decode(value.get("stdin_base64", ""), validate=True)
                    answer = owner._submit(owner._docker(value["argv"], stdin=stdin))
                except Exception as error:
                    # Some upstream graders convert a failed reader subprocess
                    # into a zero. Retain provider failures independently so
                    # they cannot become a measured task failure.
                    owner.verifier_failures.append(type(error).__name__)
                    answer = {
                        "return_code": 125,
                        "stdout": "",
                        "stderr": "Sandbox verifier transport: " + type(error).__name__,
                    }
                self.wfile.write((json.dumps(answer) + "\n").encode())

        # Unix socket names must remain short on Lustre paths. The caller supplies
        # a node-local private directory; the socket is never exposed over TCP.
        directory = Path(self.settings["rpc_dir"]) / f"saas-osb-{os.getuid()}"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
            raise ValueError("Verifier RPC directory must be private, owned by the worker and not a symlink")
        path = directory / (self.settings["episode_id"] + ".sock")
        if len(os.fsencode(path)) > 103:
            raise ValueError("Use a short node-local SAAS_OPENSANDBOX_RPC_DIR for the verifier Unix socket")
        self._rpc = socketserver.ThreadingUnixStreamServer(str(path), Handler)
        os.chmod(path, 0o600)
        self._rpc.daemon_threads = True
        self._rpc_thread = threading.Thread(target=self._rpc.serve_forever, daemon=True)
        self._rpc_thread.start()
        os.environ["SAAS_SANDBOX_VERIFIER_SOCKET"] = str(path)

    async def _docker(self, argv: list[str], *, stdin: bytes = b"") -> dict:
        if not argv or argv[0] not in {"exec", "cp", "inspect"}:
            raise ValueError("Only verifier exec, read-only cp and start-time inspection are supported")
        index, user, env, interactive = 1, None, {}, False
        if argv[0] == "exec":
            while index < len(argv) and argv[index].startswith("-"):
                flag = argv[index]
                index += 1
                if flag in {"-i", "--interactive"}:
                    interactive = True
                    continue
                if flag not in {"-u", "--user", "-e", "--env"}:
                    raise ValueError("Unsupported verifier exec option")
                argument = argv[index]
                index += 1
                if flag in {"-u", "--user"}:
                    user = argument
                else:
                    key, value = argument.split("=", 1)
                    env[key] = value
            name = argv[index]
        elif argv[0] == "cp":
            if len(argv) != 3 or ":" not in argv[1] or ":" in argv[2]:
                raise ValueError("Only docker cp CONTAINER:/FILE LOCAL_FILE is supported")
            name = argv[1].split(":", 1)[0]
        else:
            if (
                len(argv) != 4
                or argv[1] not in {"-f", "--format"}
                or argv[2].replace(" ", "") != "{{.State.StartedAt}}"
            ):
                raise ValueError("Only start-time inspection is supported")
            name = argv[3]
        services = {name: sandbox for group in self.groups.values() for name, sandbox in group.services.items()}
        if name not in services:
            raise ValueError("Verifier requested a container outside its episode")
        sandbox = services[name]
        if argv[0] == "inspect":
            from datetime import datetime

            from aiohttp import ClientTimeout

            from nemo_gym.client import request

            connection = provider_configuration(self.settings)["opensandbox"]["connection"]
            response = await request(
                "GET",
                connection["protocol"] + "://" + connection["domain"] + "/v1/sandboxes/" + sandbox.sandbox_id,
                headers={"OPEN-SANDBOX-API-KEY": connection["api_key"]},
                ssl=connection["tls_verify"],
                _max_num_tries=1,
                _max_connection_retries=0,
                timeout=ClientTimeout(total=30),
                allow_redirects=False,
            )
            try:
                if response.status != 200:
                    raise RuntimeError("Sandbox creation-time readback failed")
                value = await response.json()
                if value.get("id") != sandbox.sandbox_id:
                    raise ValueError("Sandbox readback identity changed")
                started = value["createdAt"]
                if datetime.fromisoformat(started).tzinfo is None:
                    raise ValueError("Sandbox creation timestamp has no timezone")
                return {"return_code": 0, "stdout": started + "\n", "stderr": ""}
            finally:
                response.release()
        if argv[0] == "cp":
            import tempfile

            with tempfile.TemporaryDirectory(dir=self.output) as temporary:
                target = Path(temporary) / "readback"
                await sandbox.download(argv[1].split(":", 1)[1], target)
                return {
                    "return_code": 0,
                    "stdout": "",
                    "stderr": "",
                    "file_base64": base64.b64encode(target.read_bytes()).decode(),
                }
        command = shlex.join(["env", *(key + "=" + value for key, value in env.items()), *argv[index + 1 :]])
        if interactive:
            command = "printf '%s' " + shlex.quote(base64.b64encode(stdin).decode()) + " | base64 -d | " + command
        result = await sandbox.exec(command, user=user, timeout_s=120)
        if result.error_type is not None:
            self.verifier_failures.append(result.error_type)
        return {
            "return_code": result.return_code if result.error_type is None else 125,
            "stdout": result.stdout or "",
            "stderr": result.stderr or result.error_type or "",
        }

    async def _stop(self) -> None:
        failures = []
        proxy_faults = [kind for proxy in self.proxies for kind in proxy.failures]
        for proxy in self.proxies:
            try:
                await proxy.stop()
            except Exception as error:
                failures.append(error)
        for group in self.groups.values():
            try:
                await group.stop(timeout_s=90)
            except Exception as error:
                failures.append(error)
        if failures:
            raise ExceptionGroup("SaaS sandbox cleanup failed", failures)
        self.proxies.clear()
        (self.output / "sandbox-cleanup.json").write_text(json.dumps({"confirmed": True, "scope": "known_handles"}))
        await get_global_aiohttp_client().close()
        if proxy_faults or self.verifier_failures:
            (self.output / "sandbox-transport-failures.json").write_text(
                json.dumps({"proxy": proxy_faults, "verifier": self.verifier_failures})
            )
            raise RuntimeError("App sandbox transport failed; preserve evidence and mask this episode")

    def stop_apps(self, apps: list[str]) -> None:
        if self._closed:
            return
        try:
            self._submit(self._stop())
        finally:
            if self._rpc is not None:
                self._rpc.shutdown()
                self._rpc.server_close()
                Path(self._rpc.server_address).unlink(missing_ok=True)
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)
            self._loop.close()
            self._closed = True
