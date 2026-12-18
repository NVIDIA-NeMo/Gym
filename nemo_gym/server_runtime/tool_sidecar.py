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
"""A Resources Server's HTTP tools served from a sidecar of the attempt's sandbox group.

A Resources Server declares a ``tool_sidecar`` in its config, and the sidecar in its seed's ``sandbox_group``. The
Environment Server's base class starts the group, and the Resources Server starts its tool host in the sidecar at
``/prepare_sandbox``, through a borrowed handle. The Environment Server grants the agent the address the provider
gives for the sidecar's tool port (``AsyncSandbox.sidecar(name).url(port)``, ``http://<name>:<port>`` on OpenSandbox)
with the Resources session's cookies, which the tool host reads as its own, and checks that the main container
reaches it.
After the agent closes and before ``/verify``, it asks the Resources Server to copy the session's tool state out of
the sidecar (``/tool_sidecar/import_state``), then stops the group. No tool call of the agent reaches the Resources Server process.

This module is what the Environment Server needs; the Resources Server's side, and the three roles an attempt's
Resources Server, tool host and verifier play, are in ``nemo_gym.environment.tool_sidecar``.
"""

import ipaddress
import shlex
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

from omegaconf import OmegaConf
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, JsonValue, PositiveFloat

from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SupportsSandboxSidecars, SupportsSandboxSidecarUpload
from nemo_gym.server_runtime.attempt_sandbox import SandboxGroupSidecar, SandboxGroupSpec
from nemo_gym.server_runtime.owned_sandboxes import check_network_rule
from nemo_gym.utils.network_policy import reachable_host


TOOL_STATE_IMPORTED_HEADER = "x-ng-tool-state-imported"
TOOL_SIDECAR_IMPORT_STATE_PATH = "/tool_sidecar/import_state"
# The tool host's readiness route, which anyone may call.
TOOL_HOST_READY_PATH = "/_tool_sidecar/ready"


class ToolSidecarConfig(BaseModel):
    """Where a Resources Server's tools run: a sidecar of the attempt's sandbox group, never the Resources Server process.

    The sidecar runs the Resources Server's own class, with this server's config, and serves its tool routes, so a
    tool answers as it does in process. It reaches only ``egress_hosts``, none by default. The main
    container reaches it at the address the provider gives for ``port``, ``http://<name>:<port>`` on OpenSandbox, which
    needs ``networking.enabled`` there. A restricted OpenSandbox network must enforce the tool port. The tool
    host receives its selected tool configuration and runs only with the supported stock Simple Agent.

    Attributes:
        image: The sidecar's image. One without the tool host's runtime gets it installed at the first prepare, which
            needs ``sh`` and ``bash`` in the image; an image whose runtime is baked in at the same path skips that.
        name: The sidecar's name, which is also its host name in the group.
        port: The port the tool host listens on.
        resources: The sidecar's CPU and memory, as ``SandboxSidecarSpec.resources``.
        egress_hosts: The hosts the sidecar may reach, such as a tool's own API.
        install_timeout_seconds: How long installing the runtime and starting the tool host may take.
        ready_timeout_seconds: How long the started tool host may take to answer.
    """

    model_config = ConfigDict(extra="forbid")

    image: str = Field(min_length=1)
    name: str = Field(default="tools", pattern=r"^[a-z][a-z0-9-]{0,62}$")
    port: int = Field(default=8000, ge=1024, le=65535)
    resources: dict[str, JsonValue] = Field(default_factory=lambda: {"cpu": 1, "memory_mib": 2048})
    egress_hosts: list[str] = Field(default_factory=list)
    install_timeout_seconds: PositiveFloat = 900
    ready_timeout_seconds: PositiveFloat = 120

    def check_provider(self, provider: object, *, main_has_network_policy: bool) -> None:
        """Refuse at startup a provider that cannot run this sidecar or apply its own egress, as the attempt's group
        would at every seed.

        Raises:
            ValueError: Naming what the provider lacks.
        """
        if not isinstance(provider, SupportsSandboxSidecars):
            raise ValueError(
                f"sandbox provider {getattr(provider, 'name', type(provider).__name__)!r} cannot run the tool sidecar "
                f"{self.name!r}: it runs no sidecars"
            )
        if not isinstance(provider, SupportsSandboxSidecarUpload):
            raise ValueError(f"tool sidecar {self.name!r} needs a provider that supports file upload into sidecars")
        sidecar = self.group_sidecar()
        check_network_rule(provider, sidecar.network)
        # The main container reaches the sidecar by its name only where the provider connects a group's members.
        validate_networking = getattr(provider, "validate_networking", None)
        if validate_networking is not None:
            try:
                validate_networking()
            except NotImplementedError as error:
                raise ValueError(
                    f"the main container cannot reach the tool sidecar {self.name!r} by its name: {error}"
                ) from error

        validate_sidecar = getattr(provider, "validate_sidecar", None)
        if validate_sidecar is not None:
            validate_sidecar(sidecar.spec(), main_has_network_policy=main_has_network_policy)

    def group_sidecar(self) -> SandboxGroupSidecar:
        """The sidecar the Resources Server's seed declares in its ``sandbox_group``, with its own egress and the port
        its tools are served on."""
        return SandboxGroupSidecar(
            name=self.name,
            image=self.image,
            resources=dict(self.resources),
            egress_hosts=list(self.egress_hosts),
            tools_port=self.port,
        )


class ToolSidecarImportStateRequest(BaseModel):
    """Copy the episode's tool state out of the sidecar into the Resources Server's session, before ``/verify``.

    The request carries the Resources session's cookies, which name the session in both places.

    Attributes:
        sandbox_access: Operate-scope access to the attempt's group.
    """

    model_config = ConfigDict(extra="forbid")

    sandbox_access: SandboxAccess


class ToolSidecarImportStateResponse(BaseModel):
    """Whether the sidecar's session held state the Resources Server imported."""

    imported: bool


def tool_sidecar_config_of(resources_config: Mapping[str, Any]) -> ToolSidecarConfig | None:
    """The ``tool_sidecar`` a Resources Server's config block declares, for the Environment Server that binds it."""
    raw = resources_config.get("tool_sidecar")
    if raw is None:
        return None
    return ToolSidecarConfig.model_validate(
        OmegaConf.to_container(raw, resolve=True) if OmegaConf.is_config(raw) else raw
    )


class ToolSidecarGrantError(ValueError):
    """A tool sidecar no retry can grant the agent: the attempt fails for good."""


async def checked_tool_sidecar_host(sandbox: AsyncSandbox, sidecar: str, url: str) -> str:
    """Check a tool grant against its sidecar. A shared loopback additionally needs a live provider binding."""
    origin = AnyHttpUrl(url)
    member = sandbox.sidecar(sidecar)
    if origin != AnyHttpUrl(member.url(origin.port)):
        raise ToolSidecarGrantError(f"The tool URL does not match the declared port of sandbox sidecar {sidecar!r}")
    # Use the same normalized address that the HTTP grant carries to the borrowed agent.
    canonical_url = str(origin)
    try:
        return reachable_host(canonical_url)
    except ValueError as error:
        host = urlsplit(canonical_url).hostname
        # reachable_host also refuses wildcard addresses. Only a loopback address can be a shared tool origin.
        if host and (host.lower().rstrip(".") == "localhost" or ipaddress.ip_address(host).is_loopback):
            attested = await member.attested_tool_url()
            if attested and AnyHttpUrl(attested) == origin:
                return host
        raise ToolSidecarGrantError(
            f"The provider could not confirm the shared loopback tool endpoint for sandbox sidecar {sidecar!r}"
        ) from error


async def tool_sidecar_address(
    group: SandboxGroupSpec | None,
    sandbox: AsyncSandbox | None,
    *,
    resources_server: str,
    configured: bool,
    transports: Sequence[str],
) -> str | None:
    """The address at which the main container reaches the tool host in the seed's tool sidecar, once checked; None
    when the Resources Server serves its tools in its own process.

    The address is the provider's for the sidecar's tools port (``AsyncSandbox.sidecar(name).url(port)``,
    ``http://<name>:<port>`` on OpenSandbox). It is probed from the main container as the agent's tool calls will
    reach it: with ``python3``, a request for the tool host's ready route that ignores any proxy the container's
    environment names; with only ``bash``, an HTTP request over its TCP socket.

    Args:
        group: The group the Resources Server's seed declared.
        sandbox: The attempt's group the agent borrows, the probe's main container.
        resources_server: The Resources Server's name, for the refusal.
        configured: Whether the Resources Server's config sets ``tool_sidecar``.
        transports: The Environment Server's ``resources_tool_transports``.

    Raises:
        ToolSidecarGrantError: For what no retry changes: a configured tool sidecar the seed does not declare, more than
            one, a grant other than direct_http, or an agent image with neither ``python3`` nor
            ``bash`` to probe with.
        RuntimeError: If the group is gone or the main container cannot reach the tool host.
    """
    serving = [sidecar for sidecar in (group.sidecars if group is not None else []) if sidecar.tools_port]
    name = repr(resources_server)
    if not serving:
        if configured:
            raise ToolSidecarGrantError(
                f"{name} serves its tools from a sidecar, but its seed declared no sidecar that serves them"
            )
        return None
    if len(serving) > 1:
        raise ToolSidecarGrantError(
            f"{name} declared {len(serving)} tool sidecars; an agent is granted one direct_http address"
        )
    if "direct_http" not in transports:
        raise ToolSidecarGrantError(
            f"{name} serves its tools from a sidecar, which this server grants over direct_http only"
        )
    [sidecar] = serving
    port = int(sidecar.tools_port)
    if sandbox is None:
        raise RuntimeError("the attempt's sandbox group is gone before its tool sidecar was checked")
    url = sandbox.sidecar(sidecar.name).url(port)
    host = await checked_tool_sidecar_host(sandbox, sidecar.name, url)
    if not await _reachable(sandbox, host, port):
        raise ToolSidecarGrantError(
            f"the main container has neither python3 nor bash to check that it reaches the tool sidecar at {url}; "
            "the agent is granted no tools it was not checked to reach"
        )
    return url


async def _reachable(sandbox: AsyncSandbox, host: str, port: int) -> bool:
    """Probe the tool host from the main container: False when the image has neither ``python3`` nor ``bash``.

    Raises:
        RuntimeError: If the main container cannot reach the tool host.
    """
    authority = f"[{host}]" if ":" in host else host
    ready = shlex.quote(f"http://{authority}:{port}{TOOL_HOST_READY_PATH}")
    fetch = (
        "import http.client, sys, urllib.parse; "
        "url = urllib.parse.urlsplit(sys.argv[1]); "
        "conn = http.client.HTTPConnection(url.hostname, url.port, timeout=10); "
        "conn.request('GET', url.path); "
        "status = conn.getresponse().status; print(status); sys.exit(int(status != 200))"
    )
    bash_probe = (
        'exec 3<>"/dev/tcp/$1/$2" || exit 1; '
        f"printf 'GET {TOOL_HOST_READY_PATH} HTTP/1.0\\r\\n\\r\\n' >&3; "
        'read -r proto status rest <&3 || exit 1; case "$status" in 200) exit 0;; *) exit 1;; esac'
    )
    probe = (
        "if command -v python3 >/dev/null; then "
        f"python3 -c {shlex.quote(fetch)} {ready}; "
        "elif command -v bash >/dev/null; then "
        f"bash -c {shlex.quote(bash_probe)} probe {shlex.quote(host)} {int(port)}; "
        "else exit 127; fi"
    )
    result = await sandbox.exec(probe, cwd="/", timeout_s=60)
    if result.return_code == 127 and result.error_type is None:
        return False
    if result.return_code != 0 or result.error_type is not None:
        detail = result.error_type or (result.stderr or result.stdout or "").strip()[-1000:]
        raise RuntimeError(f"The main container cannot reach the tool sidecar at {host}:{port}: {detail}")
    return True
