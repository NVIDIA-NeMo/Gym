# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standard-library SlotManager client for the separately pinned browser worker.

Gym's MCP dependency and the Browser-Use worker's MCP dependency intentionally
live in different interpreters. No Gym or OpenSandbox SDK is imported here.
"""

import json
import os
import socket
import subprocess
import time
from pathlib import Path


class OpenSandboxSlotProxy:
    """Own one controller subprocess and forward app lifecycle operations to it."""

    def __init__(self, apps: dict, slot_id: int, *, settings: dict, prefix: str) -> None:
        self.apps, self.slot_id, self.settings, self.prefix = apps, slot_id, settings, prefix
        self._process = None
        self._log = None
        self._closed = False
        directory = Path(settings["rpc_dir"]) / f"saas-osb-{os.getuid()}"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
            raise ValueError("Sandbox controller RPC directory must be private and owned by the worker")
        self.path = directory / (settings["episode_id"] + "-control.sock")
        if len(os.fsencode(self.path)) > 103:
            raise ValueError("Set a short node-local SAAS_OPENSANDBOX_RPC_DIR")
        if self.path.exists():
            raise FileExistsError("An existing episode controller must be inspected, not overwritten")

    def get_port(self, app: str) -> int:
        return 30000 + self.slot_id * 40 + int(self.apps[app]["app_index"])

    def get_container_name(self, app: str) -> str:
        return f"{self.prefix}_{self.slot_id}_{app}"

    def get_port_map(self, apps: list[str]) -> dict[str, int]:
        return {app: self.get_port(app) for app in apps}

    def get_pg_port(self, app: str) -> int | None:
        offset = self.apps[app].get("pg_port_offset")
        return self.get_port(app) + int(offset) if offset is not None else None

    def _call(self, value: dict) -> dict:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(self.settings["timeout_s"] + 180)
            stream.connect(str(self.path))
            stream.sendall((json.dumps(value) + "\n").encode())
            with stream.makefile("rb") as reader:
                result = json.loads(reader.readline(1024 * 1024))
        if not result.get("ok"):
            raise RuntimeError("Sandbox controller failed: " + result.get("error_type", "unknown"))
        return result

    def start_apps(self, apps: list[str], hostname: str = "localhost") -> None:
        output = Path(self.settings["output"])
        specification = output / "sandbox-controller.json"
        with specification.open("x") as stream:
            json.dump(
                {
                    "settings": self.settings,
                    "apps": self.apps,
                    "slot_id": self.slot_id,
                    "prefix": self.prefix,
                    "socket": str(self.path),
                },
                stream,
            )
        environment = dict(self.settings["controller_environment"])
        # Do not inject the browser interpreter's site-packages into Gym's
        # interpreter. Source code is shared; dependency environments are not.
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        self._log = (output / "sandbox-controller.log").open("ab")
        self._process = subprocess.Popen(
            [
                self.settings["controller_python"],
                "-B",
                "-m",
                "responses_api_agents.saas_bench_agent.sandbox_controller",
                str(specification),
            ],
            env=environment,
            stdout=self._log,
            stderr=self._log,
        )
        deadline = time.monotonic() + 60
        while not self.path.exists():
            if self._process.poll() is not None:
                raise RuntimeError("Sandbox controller exited before readiness; inspect sandbox-controller.log")
            if time.monotonic() >= deadline:
                raise TimeoutError("Sandbox controller did not open its local socket")
            time.sleep(0.1)
        response = self._call({"operation": "start", "apps": apps, "hostname": hostname})
        os.environ["SAAS_SANDBOX_VERIFIER_SOCKET"] = response["verifier_socket"]

    def stop_apps(self, apps: list[str]) -> None:
        if self._closed:
            return
        try:
            if self._process is not None and self._process.poll() is None and self.path.exists():
                self._call({"operation": "stop", "apps": apps})
        finally:
            if self._process is not None:
                try:
                    self._process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait()
            if self._log is not None:
                self._log.close()
            self.path.unlink(missing_ok=True)
            self._closed = True
