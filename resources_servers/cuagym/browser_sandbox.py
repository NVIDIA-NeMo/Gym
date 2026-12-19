# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Credential-side browser controller. Only provider file/exec APIs cross the boundary."""

import base64
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from nemo_gym.sandbox import Sandbox, SandboxSpec


CONFIG_PATH = "/tmp/cuagym-browser-config.json"
ENDPOINTS_PATH = "/tmp/cuagym-endpoints.json"
REQUEST_PATH = "/tmp/cuagym-browser-request.json"
RESPONSE_PATH = "/tmp/cuagym-browser-response.json"
# Browser settings, never the complete Resources Server / model / provider config.
BROWSER_FIELDS = (
    "viewport_width",
    "viewport_height",
    "post_action_screenshot_delay_seconds",
    "bring_to_front",
    "typing_backend",
    "typing_unmapped_chars",
    "normalize_key_names",
    "egress_allowlist",
    "egress_allow_extra_hosts",
    "egress_exclude_endpoint_apps",
    "hub_base_url",
)


class RemoteBrowser:
    """One isolated browser per Ray controller; no host-browser fallback."""

    def __init__(self, *, provider: Any, spec: SandboxSpec):
        self.sandbox = Sandbox(provider, spec)

    def start(self) -> None:
        self.sandbox.start()
        try:
            if not self.call("health")["healthy"]:
                raise RuntimeError("Isolated browser did not become healthy")
        except BaseException:
            self.stop()
            raise

    def call(self, operation: str, **payload: Any) -> dict[str, Any]:
        with TemporaryDirectory(prefix="cuagym-browser-") as directory:
            request = Path(directory) / "request.json"
            response = Path(directory) / "response.json"
            request.write_text(json.dumps({"operation": operation, **payload}))
            self.sandbox.upload(request, REQUEST_PATH)
            result = self.sandbox.exec("python3 -m resources_servers.cuagym.browser_rpc", timeout_s=180)
            if result.error_type or result.return_code:
                raise RuntimeError(f"Isolated browser transport failed: {result.error_type or result.return_code}")
            self.sandbox.download(RESPONSE_PATH, response)
            envelope = json.loads(response.read_text())
        if "error" in envelope:
            raise RuntimeError(f"Isolated browser failed: {envelope['error']}")
        value = envelope["result"]
        if "screenshot_b64" in value:
            value["screenshot"] = base64.b64decode(value.pop("screenshot_b64"), validate=True)
        return value

    def stop(self) -> None:
        self.sandbox.stop()


def isolated_browser_provider(provider: dict[str, Any]) -> dict[str, Any]:
    """Support the remote backend whose host grants we can reject explicitly."""
    if set(provider) != {"opensandbox"}:
        raise ValueError("CUA-Gym browsers require an isolated OpenSandbox provider")
    options = provider["opensandbox"]
    if options.get("create", {}).get("volumes") or options.get("shared_storage", {}).get("host_path"):
        raise ValueError("CUA-Gym browsers cannot mount host or shared storage")
    setup = options.get("setup", {})
    if setup.get("commands") or setup.get("env"):
        raise ValueError("CUA-Gym browsers cannot inherit provider setup commands or environment")
    if options.get("networking", {}).get("loopback_forwarding"):
        raise ValueError("CUA-Gym browsers cannot forward controller loopback")
    return provider


def browser_spec(spec: SandboxSpec, config: Any, endpoints: dict[str, Any]) -> SandboxSpec:
    """Replace arbitrary file/environment grants with explicit browser inputs."""
    settings = {name: getattr(config, name) for name in BROWSER_FIELDS}
    return replace(
        spec,
        env={"CUA_GYM_ENDPOINTS_YAML": ENDPOINTS_PATH, "HOME": "/tmp/cuagym-home"},
        files={CONFIG_PATH: json.dumps(settings), ENDPOINTS_PATH: json.dumps(endpoints)},
        entrypoint=["python3", "-m", "resources_servers.cuagym.browser_runtime"],
        workdir="/opt/gym",
        ports=(),
        sidecars=(),
        user="65532",
    )
