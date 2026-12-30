# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind an externally supervised, episode-owned SQL Server to the ARM e-label app."""

import json
import os
from pathlib import Path


def state() -> dict:
    """Require private state owned by live processes in this Slurm allocation."""
    path = Path(os.environ["SAAS_ELABEL_HYBRID_STATE"])
    stat = path.stat()
    if stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise ValueError("SQL sidecar state must be private to the current user")
    value = json.loads(path.read_text())
    if not value["active"] or value["job_id"] != os.environ.get("SLURM_JOB_ID"):
        raise ValueError("SQL sidecar belongs to another allocation or is stopped")
    for field in ["owner_pid", "vm_pid"]:
        os.kill(int(value[field]), 0)
    return value


def application_environment() -> dict[str, str]:
    """Use the original database and application credentials supplied by the supervisor."""
    value = state()
    port = int(value["sql_port"])
    if not 0 < port < 65536:
        raise ValueError("SQL sidecar port is invalid")
    return {
        "ELABEL_ADMIN_PASSWORD": value["admin_password"],
        "ConnectionStrings__DefaultConnection": (
            "Server=127.0.0.1,1433;Database=elabel;User id=sa;Password="
            + value["sql_password"]
            + ";TrustServerCertificate=True;MultipleActiveResultSets=True"
        ),
        "ELABEL_HTTP_PORT": "8080",
        "ELABEL_APP_PORT": "8081",
        "ELABEL_HTTP_BIND": "0.0.0.0",
        "TZ": "UTC",
    }


def verifier_command(argv: list[str]) -> tuple[list[str], dict[str, str]] | None:
    """Route only the owned SQL container's exec/cp operations to its private Docker socket."""
    if not os.environ.get("SAAS_ELABEL_HYBRID_STATE") or not argv or argv[0] not in {"exec", "cp"}:
        return None
    value = state()
    target = value["database_container"]
    if argv[0] == "exec":
        index = 1
        while index < len(argv) and argv[index].startswith("-"):
            option = argv[index]
            index += 2 if option in {"-e", "--env", "-u", "--user", "-w", "--workdir", "--env-file"} else 1
        targets = [argv[index]] if index < len(argv) else []
    else:
        targets = [arg.split(":", 1)[0] for arg in argv[1:] if ":" in arg]
    if target not in targets:
        return None
    if any(item != target for item in targets):
        raise ValueError("SQL sidecar copy crosses container ownership")
    client = Path(value["docker_client"])
    if not client.is_absolute() or not client.is_file():
        raise ValueError("SQL sidecar Docker client is unavailable")
    env = dict(os.environ, DOCKER_HOST="unix://" + value["docker_socket"], DOCKER_CONFIG=value["docker_config"])
    for key in ["DOCKER_CONTEXT", "DOCKER_API_VERSION", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"]:
        env.pop(key, None)
    return [str(client), *argv], env


def relay_commands(namespace_pid: int, socket_path: Path) -> tuple[list[str], list[str]]:
    """Bridge one owned SQL port through a private Unix socket without host-loopback access."""
    value = state()
    port = int(value["sql_port"])
    if not 0 < port < 65536 or namespace_pid <= 0:
        raise ValueError("Invalid SQL relay endpoint")
    host = ["socat", f"UNIX-LISTEN:{socket_path},fork,mode=0600", f"TCP:127.0.0.1:{port}"]
    guest = [
        "nsenter",
        "-t",
        str(namespace_pid),
        "-U",
        "--preserve-credentials",
        "-n",
        "socat",
        "TCP-LISTEN:1433,bind=127.0.0.1,reuseaddr,fork",
        f"UNIX-CONNECT:{socket_path}",
    ]
    return host, guest
