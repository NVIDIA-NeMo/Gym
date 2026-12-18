# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""OSWorld provider compatibility layer backed by :mod:`nemo_gym.sandbox`.

OSWorld keeps ownership of ``DesktopEnv``, controllers, task setup, actions,
and evaluation. This adapter moves only the VM container lifecycle, dynamic
port publication, and cleanup into Gym's provider-neutral Sandbox API.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from http.server import ThreadingHTTPServer
from typing import Any, TypeVar
from urllib.parse import urlsplit

import requests

from nemo_gym.sandbox import (
    Sandbox,
    SandboxEndpoint,
    SandboxSpec,
    SandboxStatus,
    create_provider,
    provider_capabilities,
)
from responses_api_agents.osworld_agent.local_forwarder import start_forwarder
from responses_api_agents.osworld_agent.runtime_errors import OSWorldGuestStartTimeoutError


LOG = logging.getLogger("nemo_gym.osworld_agent.sandbox_provider")
T = TypeVar("T")

OSWORLD_SERVER_PORT = 5000
OSWORLD_CHROMIUM_PORT = 9222
OSWORLD_VLC_PORT = 8080
# The noVNC port is the one service whose guest port is image-specific: the
# upstream OSWorld Docker image publishes 8006, while the AgentENV
# ``osworld-slim`` template runs noVNC on 6901. Everything else is fixed by
# OSWorld itself.
OSWORLD_DOCKER_VNC_PORT = 8006
OSWORLD_SLIM_VNC_PORT = 6901
OSWORLD_SERVICE_PORTS = (OSWORLD_SERVER_PORT, OSWORLD_CHROMIUM_PORT, OSWORLD_DOCKER_VNC_PORT, OSWORLD_VLC_PORT)
OSWORLD_IMAGE_ENTRYPOINT = ("/usr/bin/tini", "-s", "/run/entry.sh")
OSWORLD_QCOW2_MOUNT = "/System.qcow2"
OSWORLD_WORKLOAD_LABEL = "nemo-gym.workload=osworld"
OSWORLD_RUN_ID_LABEL = "nemo-gym.run-id"
OPENSANDBOX_POOL_VM_PATH = "opensandbox-pool-managed"
AGENTENV_TEMPLATE_VM_PATH = "agentenv-template-managed"

# The AgentEnv `osworld-v2` snapshot is older than the current external Chrome
# repository key and contains two Chrome apt sources. Disable only the stale
# duplicate; the `chrome-stable/deb` source remains enabled. The snapshot also
# runs task setup as the desktop user, while bare `update-desktop-database`
# attempts to update read-only system directories. Route that no-argument user
# invocation to the per-user applications directory. Both repairs happen before
# official task setup and are restricted to this one immutable template.
_AGENTENV_OSWORLD_V2_COMPAT_SCRIPT = r"""
set -eu
for source_file in /etc/apt/sources.list /etc/apt/sources.list.d/*.list; do
  [ -f "$source_file" ] || continue
  if grep -q 'https://dl.google.com/linux/chrome/deb' "$source_file"; then
    echo password | sudo -S sed -i \
      '\|https://dl.google.com/linux/chrome/deb|{ /^[[:space:]]*#/! s|^|# nemo-gym disabled stale duplicate: |; }' \
      "$source_file"
  fi
done
wrapper="$(mktemp)"
cat >"$wrapper" <<'EOF'
#!/bin/sh
if [ "$#" -eq 0 ] && [ "$(id -u)" -ne 0 ]; then
  target="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  mkdir -p "$target"
  exec /usr/bin/update-desktop-database "$target"
fi
exec /usr/bin/update-desktop-database "$@"
EOF
echo password | sudo -S install -m 0755 "$wrapper" /usr/local/bin/update-desktop-database
rm -f "$wrapper"
echo AGENTENV_OSWORLD_V2_COMPAT_READY
"""

# Disable LibreOffice's "Keep Current Format?" alien-format warning so evaluator
# postconfig ctrl+s saves xlsx silently instead of blocking on a modal dialog.
_SAVE_CONFIG_SCRIPT = (
    "export DISPLAY=:0; "
    "XCU=$HOME/.config/libreoffice/4/user/registrymodifications.xcu; "
    'mkdir -p "$(dirname "$XCU")"; '
    '[ -f "$XCU" ] || printf \'<?xml version="1.0" encoding="UTF-8"?>\\n'
    '<oor:items xmlns:oor="http://openoffice.org/2001/registry">\\n</oor:items>\\n\' > "$XCU"; '
    'grep -q WarnAlienFormat "$XCU" || sed -i '
    '\'s#</oor:items>#<item oor:path="/org.openoffice.Office.Common/Save/Document">'
    '<prop oor:name="WarnAlienFormat" oor:op="fuse"><value>false</value></prop></item>'
    '</oor:items>#\' "$XCU"; '
    "pkill -x soffice.bin 2>/dev/null; pkill -f 'oosplash' 2>/dev/null; echo SAVE_CONFIG_DONE"
)


def _resolve_pool_vm_path(sandbox_provider: Mapping[str, Any], path_to_vm: Any) -> Any:
    """Return a sentinel when the guest image is owned server-side.

    DesktopEnv asks its VM manager to resolve an empty path, and
    DockerVMManager answers by downloading OSWorld's ~11 GB qcow2 -- once per
    task. Both an OpenSandbox pool and an AgentENV template already hold the
    guest, so the path exists only to keep DesktopEnv from reaching for the
    manager at all.
    """

    provider_name = str(next(iter(sandbox_provider), "")).lower().strip()
    if path_to_vm:
        return path_to_vm
    if provider_name == "opensandbox":
        return OPENSANDBOX_POOL_VM_PATH
    if provider_name == "e2b":
        return AGENTENV_TEMPLATE_VM_PATH
    return path_to_vm


async def with_sandbox_provider(sandbox_provider: Mapping[str, Any], call: Callable[[Any], Awaitable[T]]) -> T:
    """Run ``call`` with a provider built from ``sandbox_provider``, then close the provider."""
    provider = create_provider(sandbox_provider)
    try:
        return await call(provider)
    finally:
        aclose = getattr(provider, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()


async def _snapshots_keep_processes(provider: Any) -> bool:
    return "processes" in provider_capabilities(provider).snapshot_keeps


def _string_list(value: Any, *, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return list(value)
    raise TypeError(f"{field} must be a string or list of strings")


def _has_option(args: list[str], flag: str, value: str) -> bool:
    return any(
        (item == flag and index + 1 < len(args) and args[index + 1] == value) or item == f"{flag}={value}"
        for index, item in enumerate(args)
    )


def _parse_plain_http_endpoint(resolved: SandboxEndpoint, port: int) -> tuple[str, int]:
    """Return the host/port shape accepted by unmodified OSWorld controllers."""

    if resolved.headers:
        raise ValueError(
            f"Sandbox endpoint for OSWorld port {port} requires headers; "
            "the current OSWorld controllers support direct endpoints only"
        )
    parsed = urlsplit(resolved.endpoint)
    if parsed.scheme != "http":
        raise ValueError(
            f"Sandbox endpoint for OSWorld port {port} must use direct HTTP, got scheme {parsed.scheme!r}"
        )
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise ValueError(
            f"Sandbox endpoint for OSWorld port {port} must be a plain origin without credentials, path, or query"
        )
    if parsed.hostname is None or parsed.port is None:
        raise ValueError(f"Sandbox endpoint for OSWorld port {port} has no host/port")
    return parsed.hostname, parsed.port


def _http_origin(host: str, port: int) -> str:
    formatted_host = f"[{host}]" if ":" in host else host
    return f"http://{formatted_host}:{port}"


def _url_without_credentials(url: str) -> str:
    """``url`` for a log: no user info, query or fragment, which can carry credentials."""
    parts = urlsplit(url)
    return parts._replace(netloc=parts.netloc.rpartition("@")[2], query="", fragment="").geturl()


def _uses_remote_docker_daemon() -> bool:
    """Return whether Docker bind mounts and devices resolve on another host."""

    explicit = os.environ.get("OSWORLD_DOCKER_REMOTE", "").strip().lower()
    if explicit:
        if explicit in {"1", "true", "yes"}:
            return True
        if explicit in {"0", "false", "no"}:
            return False
        raise ValueError("OSWORLD_DOCKER_REMOTE must be one of 1/true/yes or 0/false/no")

    docker_host = os.environ.get("DOCKER_HOST", "").strip()
    if not docker_host:
        return False
    return urlsplit(docker_host).scheme.lower() not in {"", "unix", "npipe"}


class GymSandboxDesktopProvider:
    """Implement OSWorld's provider contract with one Gym Sandbox per VM."""

    def __init__(
        self,
        sandbox_provider: Mapping[str, Any],
        sandbox_spec: Mapping[str, Any],
        *,
        require_kvm: bool = True,
        ready_timeout_s: float = 600.0,
        ready_poll_s: float = 2.0,
        vnc_guest_port: int | None = None,
        cleanup_timeout_s: float = 120.0,
        snapshot_id: str | None = None,
    ) -> None:
        if not isinstance(sandbox_provider, Mapping) or len(sandbox_provider) != 1:
            raise ValueError("sandbox_provider must be a single-key Gym Sandbox provider config")
        if not isinstance(sandbox_spec, Mapping):
            raise TypeError("sandbox_spec must be a mapping")
        if ready_timeout_s <= 0:
            raise ValueError("ready_timeout_s must be > 0")
        if ready_poll_s <= 0:
            raise ValueError("ready_poll_s must be > 0")

        self._sandbox_provider = copy.deepcopy(dict(sandbox_provider))
        self._sandbox_provider_name = str(next(iter(self._sandbox_provider))).lower().strip()
        if self._sandbox_provider_name not in {"docker", "opensandbox", "e2b"}:
            raise ValueError(
                "The OSWorld Gym Sandbox deployment requires Gym's Docker, "
                "OpenSandbox or E2B provider, "
                f"got {self._sandbox_provider_name!r}"
            )
        self._sandbox_spec = copy.deepcopy(dict(sandbox_spec))
        # E2B templates carry their own service layout; osworld-slim's noVNC
        # listens on 6901 rather than the Docker image's 8006. An explicit
        # value always wins so a differently-built template can say so.
        if vnc_guest_port is None:
            vnc_guest_port = OSWORLD_SLIM_VNC_PORT if self._sandbox_provider_name == "e2b" else OSWORLD_DOCKER_VNC_PORT
        if isinstance(vnc_guest_port, bool) or not isinstance(vnc_guest_port, int) or not 1 <= vnc_guest_port <= 65535:
            raise ValueError(f"vnc_guest_port must be a TCP port between 1 and 65535, got {vnc_guest_port!r}")
        self._vnc_guest_port = vnc_guest_port
        self._service_ports = (
            OSWORLD_SERVER_PORT,
            OSWORLD_CHROMIUM_PORT,
            self._vnc_guest_port,
            OSWORLD_VLC_PORT,
        )
        if len(set(self._service_ports)) != len(self._service_ports):
            raise ValueError(f"vnc_guest_port {vnc_guest_port} collides with another OSWorld service port")
        self._require_kvm = bool(require_kvm)
        self._ready_timeout_s = float(ready_timeout_s)
        self._ready_poll_s = float(ready_poll_s)
        self._cleanup_timeout_s = float(cleanup_timeout_s)
        # The first start creates the guest from this snapshot instead of the image.
        self._snapshot_id = snapshot_id
        self._sandbox: Sandbox | None = None
        self._forwarders: list[ThreadingHTTPServer] = []
        self._host: str | None = None
        self.server_port: int | None = None
        self.chromium_port: int | None = None
        self.vnc_port: int | None = None
        self.vlc_port: int | None = None

    def _build_spec(self, path_to_vm: str, *, headless: bool, os_type: str) -> SandboxSpec:
        if os_type.lower() not in {"ubuntu", "linux"}:
            raise ValueError(f"Gym Sandbox OSWorld adapter currently supports Ubuntu only, got {os_type!r}")

        values = copy.deepcopy(self._sandbox_spec)
        values["ports"] = list(dict.fromkeys([*(values.get("ports") or ()), *self._service_ports]))

        metadata = dict(values.get("metadata") or {})
        metadata.setdefault("workload", "osworld")
        metadata.setdefault(
            "osworld-provider",
            f"gym-{self._sandbox_provider_name}-sandbox",
        )
        run_id = os.environ.get("OSWORLD_RUN_ID", "").strip()
        if run_id:
            metadata.setdefault("run-id", run_id)
        values["metadata"] = metadata

        if self._sandbox_provider_name == "e2b":
            # The reusable agent config declares OpenSandbox's provider options,
            # and OmegaConf merges rather than replaces, so an empty override in
            # the generated env.yaml still arrives carrying `skip_health_check`
            # and `extensions`. E2B rejects any option it does not know, so keep
            # only the one it accepts instead of trusting the merged mapping.
            provider_options = {
                key: value
                for key, value in (values.get("provider_options") or {}).items()
                if key == "template" and value is not None
            }
            if not values.get("image") and not provider_options.get("template"):
                raise ValueError(
                    "E2B OSWorld sandboxes start from a prebuilt template; set "
                    "sandbox_spec.image to the template name or "
                    "sandbox_spec.provider_options.template to a tagged name or template ID"
                )
            values["provider_options"] = provider_options
            values.setdefault("ttl_s", 7200)
            values.setdefault("ready_timeout_s", self._ready_timeout_s)
            # The template fixes the entrypoint, the CPU/memory shape and the
            # qcow2-free boot, so the Docker profile's entrypoint, resources and
            # QEMU sizing env are meaningless here. E2B rejects `entrypoint`
            # outright, and warns or raises on `resources`, so they are dropped
            # rather than forwarded.
            template_fields = {
                key: values[key]
                for key in (
                    "image",
                    "ttl_s",
                    "ready_timeout_s",
                    "ports",
                    "metadata",
                    "provider_options",
                )
                if key in values
            }
            return SandboxSpec(**template_fields)

        if self._sandbox_provider_name == "opensandbox":
            if not values.get("image"):
                raise ValueError(
                    "OpenSandbox OSWorld Pool allocation requires sandbox_spec.image "
                    "for SDK validation; the Pool still supplies the actual OSWorld VM"
                )
            provider_options = dict(values.get("provider_options") or {})
            extensions = dict(provider_options.get("extensions") or {})
            if not extensions.get("poolRef"):
                raise ValueError("OpenSandbox OSWorld sandbox_spec requires provider_options.extensions.poolRef")
            provider_options["extensions"] = extensions
            values["provider_options"] = provider_options
            values.setdefault("ttl_s", 7200)
            values.setdefault("ready_timeout_s", self._ready_timeout_s)
            # The SDK requires an image argument even for Pool allocation, but
            # poolRef supplies the actual prebuilt OSWorld VM. The reusable
            # profile's entrypoint, environment, and resources remain Docker-
            # specific and are intentionally discarded.
            pool_fields = {
                key: values[key]
                for key in (
                    "image",
                    "ttl_s",
                    "ready_timeout_s",
                    "ports",
                    "metadata",
                    "provider_options",
                )
                if key in values
            }
            return SandboxSpec(**pool_fields)

        vm_path = os.path.realpath(os.path.abspath(os.path.expanduser(path_to_vm)))
        remote_docker = _uses_remote_docker_daemon()
        if not remote_docker and (not os.path.isfile(vm_path) or not os.access(vm_path, os.R_OK)):
            raise FileNotFoundError(f"OSWorld base qcow2 is not readable: {vm_path}")

        if not values.get("image"):
            raise ValueError("sandbox_spec.image is required for OSWorld")

        environment = dict(values.get("env") or {})
        environment.setdefault("DISK_SIZE", "32G")
        environment.setdefault("RAM_SIZE", "4G")
        environment.setdefault("CPU_CORES", "4")
        environment.setdefault("HEADLESS", "Y" if headless else "N")
        environment["KVM"] = "Y" if self._require_kvm else "N"
        values["env"] = environment
        values.setdefault("entrypoint", list(OSWORLD_IMAGE_ENTRYPOINT))

        provider_options = dict(values.get("provider_options") or {})
        volumes = _string_list(provider_options.get("volumes"), field="volumes")
        if any(f":{OSWORLD_QCOW2_MOUNT}" in volume for volume in volumes):
            raise ValueError(f"sandbox_spec already mounts {OSWORLD_QCOW2_MOUNT}; the adapter owns this mount")
        volumes.append(f"{vm_path}:{OSWORLD_QCOW2_MOUNT}:ro")
        provider_options["volumes"] = volumes

        run_args = _string_list(provider_options.get("run_args"), field="run_args")
        if not _has_option(run_args, "--label", OSWORLD_WORKLOAD_LABEL):
            run_args.extend(["--label", OSWORLD_WORKLOAD_LABEL])
        run_id_label = f"{OSWORLD_RUN_ID_LABEL}={run_id}"
        if run_id and not _has_option(run_args, "--label", run_id_label):
            run_args.extend(["--label", run_id_label])
        if not _has_option(run_args, "--cap-add", "NET_ADMIN"):
            run_args.extend(["--cap-add", "NET_ADMIN"])
        if self._require_kvm and not _has_option(run_args, "--device", "/dev/kvm"):
            run_args.extend(["--device", "/dev/kvm"])
        provider_options["run_args"] = run_args

        values["provider_options"] = provider_options
        return SandboxSpec(**values)

    def _resolve_service_endpoints(self, sandbox: Sandbox) -> tuple[str, dict[int, int]]:
        endpoints = {container_port: sandbox.endpoint(container_port) for container_port in self._service_ports}

        # Preserve the zero-hop path for local Docker or a routed Pod network.
        try:
            direct = {
                container_port: _parse_plain_http_endpoint(endpoint, container_port)
                for container_port, endpoint in endpoints.items()
            }
        except ValueError:
            direct = {}
        if direct:
            hosts = {host for host, _ in direct.values()}
            if len(hosts) == 1:
                return hosts.pop(), {
                    container_port: endpoint_port for container_port, (_, endpoint_port) in direct.items()
                }

        # OpenSandbox's externally reachable endpoint is a path-based gateway
        # URL. OSWorld only understands a shared host plus four integer ports,
        # so give each service a loopback forwarder. The forwarder also carries
        # Chrome CDP WebSockets and injects any route headers.
        forwarders: list[ThreadingHTTPServer] = []
        forwarded_ports: dict[int, int] = {}
        try:
            for container_port, endpoint in endpoints.items():
                server, local_port = start_forwarder(
                    endpoint.endpoint,
                    endpoint.headers,
                    timeout_s=max(self._ready_timeout_s, 300.0),
                )
                forwarders.append(server)
                forwarded_ports[container_port] = local_port
        except BaseException:
            for server in forwarders:
                server.shutdown()
                server.server_close()
            raise

        self._forwarders.extend(forwarders)
        return "127.0.0.1", forwarded_ports

    def _stop_forwarders(self) -> None:
        forwarders = self._forwarders
        self._forwarders = []
        for server in forwarders:
            with contextlib.suppress(Exception):
                server.shutdown()
            with contextlib.suppress(Exception):
                server.server_close()

    def _wait_for_vm_ready(self, sandbox: Sandbox, host: str, server_port: int) -> None:
        deadline = time.monotonic() + self._ready_timeout_s
        last_error = "guest readiness was not attempted"
        last_status: int | None = None
        last_body = b""
        url = f"{_http_origin(host, server_port)}/screenshot"
        with requests.Session() as session:
            session.trust_env = False
            while time.monotonic() < deadline:
                try:
                    response = session.get(url, timeout=(5.0, 10.0))
                    if response.status_code == 200 and response.content:
                        return
                    last_error = f"HTTP {response.status_code}, bytes={len(response.content)}"
                    last_status = response.status_code
                    last_body = response.content[:512]
                except requests.RequestException as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    last_status = None
                    last_body = b""

                status = sandbox.status()
                if status in {SandboxStatus.ERROR, SandboxStatus.STOPPED}:
                    raise RuntimeError(
                        f"Gym Sandbox stopped before the OSWorld guest became ready: status={status.value}"
                    )
                time.sleep(min(self._ready_poll_s, max(deadline - time.monotonic(), 0.0)))
        raise OSWorldGuestStartTimeoutError(
            f"OSWorld guest did not become ready within {self._ready_timeout_s:g}s: {last_error}",
            provider=self._sandbox_provider_name,
            http_status=last_status,
            sandbox_id=sandbox.sandbox_id,
            url=_url_without_credentials(url),
            body_head=last_body.decode("utf-8", errors="replace"),
        )

    def _agentenv_template_name(self) -> str:
        if self._sandbox_provider_name != "e2b":
            return ""
        provider_options = self._sandbox_spec.get("provider_options") or {}
        return str(provider_options.get("template") or self._sandbox_spec.get("image") or "").strip()

    def _guest_execute(self, host: str, server_port: int, command: str) -> dict[str, Any]:
        url = f"{_http_origin(host, server_port)}/execute"
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(
                url,
                json={"command": command, "shell": True},
                timeout=(5.0, 60.0),
            )
            response.raise_for_status()
            try:
                payload = response.json()
                return payload if isinstance(payload, dict) else {"output": response.text}
            except ValueError:
                return {"output": response.text}

    def _prepare_guest_after_boot(self, host: str, server_port: int) -> None:
        """Apply boot-image drift repairs and silent LibreOffice save config once on fresh boot."""
        if self._agentenv_template_name() == "osworld-v2":
            result = self._guest_execute(host, server_port, _AGENTENV_OSWORLD_V2_COMPAT_SCRIPT)
            returncode = result.get("returncode", result.get("exit_code", 0))
            if returncode not in (None, 0):
                raise RuntimeError(
                    f"AgentEnv osworld-v2 compatibility setup failed with return code {returncode}: {result!r}"
                )
            LOG.info("AgentEnv osworld-v2 compatibility setup applied")

        try:
            result = self._guest_execute(host, server_port, _SAVE_CONFIG_SCRIPT)
            LOG.info("Save-config applied (WarnAlienFormat off): %r", str(result)[:80])
        except Exception as exc:  # noqa: BLE001 - best-effort; never fail fresh startup
            LOG.warning("Could not apply save-config (proceeding): %r", exc)

    def start_emulator(self, path_to_vm: str, headless: bool, os_type: str) -> None:
        if self._sandbox is not None:
            raise RuntimeError("OSWorld Gym Sandbox emulator is already running")

        snapshot_id, self._snapshot_id = self._snapshot_id, None
        sandbox = Sandbox(self._sandbox_provider)
        try:
            sandbox.start(self._build_spec(path_to_vm, headless=headless, os_type=os_type), snapshot_id=snapshot_id)
            host, ports = self._resolve_service_endpoints(sandbox)
            self._wait_for_vm_ready(sandbox, host, ports[OSWORLD_SERVER_PORT])
            if snapshot_id is None:
                self._prepare_guest_after_boot(host, ports[OSWORLD_SERVER_PORT])
        except BaseException as startup_error:
            # Log before cleaning up. `Sandbox.stop()` waits on the sync loop for
            # SYNC_OPERATION_TIMEOUT_S, an hour by default, and the raise below
            # is what carries the diagnosis -- so a slow cleanup does not just
            # delay recovery, it hides why the start failed for that whole hour.
            readiness = ""
            if isinstance(startup_error, OSWorldGuestStartTimeoutError):
                readiness = (
                    f" (sandbox_id={startup_error.sandbox_id} url={startup_error.url} "
                    f"body={startup_error.body_head!r})"
                )
            LOG.warning(
                "OSWorld sandbox start failed on provider=%s: %s: %s%s",
                self._sandbox_provider_name,
                type(startup_error).__name__,
                startup_error,
                readiness,
            )
            self._stop_forwarders()
            # Best-effort, and bounded: a cleanup that cannot finish must not
            # outlive the failure it is cleaning up after.
            cleanup = threading.Thread(target=self._stop_quietly, args=(sandbox,), daemon=True)
            cleanup.start()
            cleanup.join(self._cleanup_timeout_s)
            if cleanup.is_alive():
                LOG.warning(
                    "OSWorld sandbox cleanup did not finish within %.0fs; abandoning it to the TTL",
                    self._cleanup_timeout_s,
                )
            raise

        self._sandbox = sandbox
        self._host = host
        self.server_port = ports[OSWORLD_SERVER_PORT]
        self.chromium_port = ports[OSWORLD_CHROMIUM_PORT]
        self.vnc_port = ports[self._vnc_guest_port]
        self.vlc_port = ports[OSWORLD_VLC_PORT]
        if snapshot_id is not None:
            LOG.info(
                "OSWorld guest is ready in Gym Sandbox provider=%s (from snapshot_id=%s)",
                self._sandbox_provider_name,
                snapshot_id,
            )
        else:
            LOG.info("OSWorld guest is ready in Gym Sandbox provider=%s", self._sandbox_provider_name)

    @staticmethod
    def _stop_quietly(sandbox: Sandbox) -> None:
        with contextlib.suppress(Exception):
            sandbox.stop()

    def get_ip_address(self, path_to_vm: str) -> str:
        del path_to_vm
        if self._host is None or None in {
            self.server_port,
            self.chromium_port,
            self.vnc_port,
            self.vlc_port,
        }:
            raise RuntimeError("OSWorld Gym Sandbox emulator has not started")
        host = f"[{self._host}]" if ":" in self._host else self._host
        return f"{host}:{self.server_port}:{self.chromium_port}:{self.vnc_port}:{self.vlc_port}"

    def snapshot(self, *, name: str) -> str:
        """Snapshot the running guest, memory and processes included, and return once it can start guests.

        The caller owns the snapshot and deletes it with the provider's ``delete_snapshot``.
        """
        if self._sandbox is None:
            raise RuntimeError("OSWorld Gym Sandbox emulator has not started")
        if not asyncio.run(with_sandbox_provider(self._sandbox_provider, _snapshots_keep_processes)):
            raise NotImplementedError(
                f"Sandbox provider {self._sandbox_provider_name!r} snapshots do not keep running processes, "
                "so a guest started from one would lose the task setup's desktop state"
            )
        snapshot_id = self._sandbox.snapshot(name=name)

        async def wait_ready(provider: Any) -> None:
            try:
                await provider.wait_snapshot_ready(snapshot_id)
            except BaseException:
                with contextlib.suppress(Exception):
                    await provider.delete_snapshot(snapshot_id)
                raise

        asyncio.run(with_sandbox_provider(self._sandbox_provider, wait_ready))
        LOG.info("Created OSWorld sandbox snapshot name=%s snapshot_id=%s", name, snapshot_id)
        return snapshot_id

    def save_state(self, path_to_vm: str, snapshot_name: str) -> None:
        del path_to_vm, snapshot_name
        raise NotImplementedError(
            "Live VM snapshots are not available for Gym Sandbox OSWorld; "
            "the read-only qcow2 base is restored by recreating the sandbox"
        )

    def revert_to_snapshot(self, path_to_vm: str, snapshot_name: str) -> None:
        del snapshot_name
        self.stop_emulator(path_to_vm)

    def stop_emulator(self, path_to_vm: str, region: str | None = None, *args: Any, **kwargs: Any) -> None:
        del path_to_vm, region, args, kwargs
        sandbox = self._sandbox
        self._sandbox = None
        self._host = None
        self.server_port = None
        self.chromium_port = None
        self.vnc_port = None
        self.vlc_port = None
        self._stop_forwarders()
        if sandbox is not None:
            sandbox.stop()
