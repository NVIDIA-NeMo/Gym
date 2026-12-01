# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve the pinned SaaS registry into Gym Sandbox Compose workloads.

No Docker daemon, host image architecture, or task verifier is used to plan a
workload. Unsupported Docker options fail before any sandbox is created.
"""

import copy
import hashlib
import json
import os
import re
import shlex
from pathlib import Path
from string import Template

import yaml


IMAGE_REVISION = "7dd94efc5325b8d11a49b5576eaa8abee1fa4aaf"
_DIGEST = re.compile(r"[^\s]+@sha256:[0-9a-f]{64}")


def read_images(path: Path, *, registry: Path) -> dict:
    """Require immutable OCI images and bind their launch metadata to this registry."""
    value = json.loads(path.read_text())
    if value.get("benchmark_version") != "v1.1" or value.get("image_revision") != IMAGE_REVISION:
        raise ValueError("OpenSandbox images must identify the SaaS v1.1 image release")
    if value.get("registry_sha256") != hashlib.sha256(registry.read_bytes()).hexdigest():
        raise ValueError("OpenSandbox image manifest targets another app registry")
    if value.get("platform") not in {"linux/amd64", "linux/arm64"}:
        raise ValueError("Declare the sandbox service platform, independently of the client platform")
    if not value.get("images"):
        raise ValueError("OpenSandbox image manifest contains no images")
    if value.get("registry_verified") is not True:
        raise ValueError("Image inventory is not a registry-verified deployment manifest")
    for alias, image in value["images"].items():
        if not _DIGEST.fullmatch(image.get("uri", "")):
            raise ValueError("Pin every OCI image by digest: " + alias)
        for key in ["entrypoint", "cmd"]:
            if not isinstance(image.get(key), list) or not all(isinstance(v, str) for v in image[key]):
                raise ValueError("Image launch metadata must contain argv lists: " + alias)
        if not isinstance(image.get("environment", {}), dict):
            raise ValueError("Image environment must be a mapping: " + alias)
    return value


def _docker_run(command: str) -> dict:
    tokens = shlex.split(command)
    if tokens[:2] != ["docker", "run"]:
        raise ValueError("Expected a declarative docker run app definition")
    result = {"environment": {}, "ports": []}
    index = 2
    while index < len(tokens) and tokens[index].startswith("-"):
        token = tokens[index]
        index += 1
        if token in {"-d", "--detach", "--rm"}:
            continue
        if "=" in token:
            token, argument = token.split("=", 1)
        else:
            if index == len(tokens):
                raise ValueError("Missing Docker option value")
            argument = tokens[index]
            index += 1
        if token == "--name":
            result["container_name"] = argument
        elif token in {"-p", "--publish"}:
            pieces = argument.split(":")
            if len(pieces) != 2 or not all(p.isdecimal() for p in pieces):
                raise ValueError("Only explicit numeric TCP app ports are supported")
            result["ports"].append({"published": int(pieces[0]), "target": int(pieces[1])})
        elif token in {"-e", "--env"}:
            key, separator, value = argument.partition("=")
            if not separator:
                # Proxy credentials from the submitting host must not leak into apps.
                if os.environ.get(key):
                    raise ValueError("Resolve host-inherited app environment explicitly: " + key)
                continue
            result["environment"][key] = value
        elif token == "--entrypoint":
            result["entrypoint"] = [argument] if argument else []
        elif token == "--ulimit":
            key, limits = argument.split("=", 1)
            soft, hard = limits.split(":", 1)
            result.setdefault("ulimits", {})[key] = {"soft": int(soft), "hard": int(hard)}
        elif token in {"-u", "--user"}:
            result["user"] = argument
        elif token in {"-w", "--workdir"}:
            result["working_dir"] = argument
        elif token == "--add-host":
            if argument != "host.docker.internal:host-gateway":
                raise ValueError("Unsupported host gateway mapping")
            # These bundled all-in-one images use the host alias for their own services.
            result.setdefault("extra_hosts", {})["host.docker.internal"] = "127.0.0.1"
        else:
            raise ValueError("Unsupported Docker option: " + token)
    if index == len(tokens):
        raise ValueError("Missing app image")
    result["image"] = tokens[index]
    if tokens[index + 1 :]:
        result["command"] = tokens[index + 1 :]
    return result


def app_plan(*, root: Path, app: str, prefix: str, port: int, hostname: str, images: dict) -> dict:
    """Preserve upstream commands, environment, health checks, dependencies and volumes."""
    registry = yaml.safe_load((root / "saas_bench/apps.yaml").read_text())["apps"]
    if app not in registry:
        raise ValueError("Unknown SaaS app: " + app)
    config = registry[app]
    if config.get("start_type") == "compose":
        template = (root / config["compose_template_file"]).resolve(strict=True)
        if not template.is_relative_to((root / "docker").resolve()):
            raise ValueError("Compose template leaves the pinned Docker definition directory")
        document = yaml.safe_load(
            Template(template.read_text()).safe_substitute(prefix=prefix, port=port, hostname=hostname)
        )
    else:
        substitutions = {
            "container": prefix,
            "port": port,
            "hostname": hostname,
            "pg_port": port + int(config.get("pg_port_offset", 1000)),
        }
        command = re.sub(r"\{(container|port|hostname|pg_port)\}", lambda m: str(substitutions[m[1]]), config["start"])
        document = {"services": {prefix: _docker_run(command)}}
    document = copy.deepcopy(document)
    document.pop("version", None)
    for name, service in document["services"].items():
        alias = service["image"]
        if alias not in images["images"]:
            raise ValueError("App image is absent from the admitted OCI manifest: " + alias)
        metadata = images["images"][alias]
        service["image"] = metadata["uri"]
        if app == "recipya" and service.get("command", [])[:2] == ["sh", "-c"]:
            # The registry supplies a config/bootstrap shell, replacing the
            # image's [recipya, serve] entrypoint rather than appending to it.
            service["entrypoint"] = []
        entrypoint_override = "entrypoint" in service
        if not entrypoint_override:
            service["entrypoint"] = list(metadata["entrypoint"])
        if "command" not in service:
            service["command"] = [] if entrypoint_override else list(metadata["cmd"])
        if not service["entrypoint"] and not service["command"]:
            raise ValueError("Image has no resolved launch command: " + alias)
        environment = service.get("environment", {})
        if isinstance(environment, list):
            environment = dict(item.split("=", 1) for item in environment)
        service["environment"] = {**metadata.get("environment", {}), **environment}
        sidecar = config.get("start_type") == "compose" and name not in {prefix, prefix + "-community"}
        resource_prefix = "sidecar_" if sidecar else ""
        limits = {}
        for field, compose_field in [("cpu", "cpus"), ("memory", "memory")]:
            value = config.get(resource_prefix + field + "_limit", config.get(resource_prefix + field))
            if value is not None:
                limits[compose_field] = str(value)
        if limits:
            service.setdefault("deploy", {}).setdefault("resources", {}).setdefault("limits", {}).update(limits)
        if metadata.get("working_dir"):
            service.setdefault("working_dir", metadata["working_dir"])
        # Image USER remains on the image. Reapplying it as an exec override
        # would change image-default UID:GID handling (e.g. root:root).
        for key in ["ports", "volumes"]:
            normalized = []
            for item in service.get(key, []):
                if isinstance(item, dict):
                    normalized.append(item)
                elif key == "ports":
                    published, target = str(item).split(":")
                    normalized.append({"published": int(published), "target": int(target)})
                else:
                    pieces = item.split(":")
                    normalized.append(
                        {
                            "type": "volume",
                            "source": pieces[0],
                            "target": pieces[1],
                            "read_only": len(pieces) == 3 and pieces[2] == "ro",
                        }
                    )
            if key in service:
                service[key] = normalized
        if isinstance(service.get("depends_on"), list):
            service["depends_on"] = {name: {"condition": "service_started"} for name in service["depends_on"]}
        networks = service.get("networks")
        if isinstance(networks, list):
            service["networks"] = {name: {} for name in networks}
        limits = service.pop("ulimits", {})
        if "memlock" in limits and service["environment"].get("bootstrap.memory_lock") == "false":
            # This service explicitly disables Elasticsearch memory locking for
            # Kubernetes; do not request an unused unlimited memlock capability.
            limits.pop("memlock")
        if limits:
            if set(limits) != {"nofile"}:
                raise ValueError("Only the registry's nofile ulimit is supported")
            nofile = limits["nofile"]
            if nofile["soft"] != nofile["hard"] or int(nofile["soft"]) <= 0:
                raise ValueError("Expected an equal positive nofile soft/hard limit")
            command = [*service["entrypoint"], *service["command"]]
            service["entrypoint"] = [
                "/bin/sh",
                "-c",
                f'ulimit -n {int(nofile["soft"])} && exec "$@"',
                "saas-app",
                *command,
            ]
            service["command"] = []
    return document
