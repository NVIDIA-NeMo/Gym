# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ECS Fargate sandbox provider.

Adapts :mod:`engine` (one stateful ``EcsFargateSandbox`` per sandbox) to Gym's ``SandboxProvider``
contract: per-sandbox engine state lives in ``SandboxHandle.raw`` and the provider methods delegate
to it. The model endpoint is reached directly from the sandbox, or via the SSH reverse tunnel when
``outside_endpoints`` are supplied through ``spec.provider_options``.
"""

from __future__ import annotations

import math
import os
import socket
import string
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from nemo_gym.sandbox.providers.base import (
    SandboxCapabilities,
    SandboxCreateError,
    SandboxExecResult,
    SandboxHandle,
    SandboxResources,
    SandboxSpec,
    SandboxStatus,
)
from nemo_gym.sandbox.providers.ecs_fargate import engine
from nemo_gym.sandbox.providers.utils import require_shell_text


def _outside_endpoints(spec: SandboxSpec) -> list[engine.OutsideEndpoint]:
    raw = spec.provider_options.get("outside_endpoints") or []
    endpoints = []
    for item in raw:
        if isinstance(item, engine.OutsideEndpoint):
            endpoints.append(item)
        else:
            endpoints.append(engine.OutsideEndpoint(url=item["url"], env_var=item["env_var"]))
    return endpoints


def _volumes(spec: SandboxSpec) -> list[engine.VolumeMount]:
    raw = spec.provider_options.get("volumes") or []
    volumes = []
    for item in raw:
        if isinstance(item, engine.VolumeMount):
            volumes.append(item)
        else:
            volumes.append(engine.VolumeMount(**item))
    return volumes


def _engine_spec(spec: SandboxSpec) -> engine.SandboxSpec:
    if spec.image is None:
        raise SandboxCreateError("ECS Fargate sandbox requires SandboxSpec.image")
    entrypoint = " ".join(spec.entrypoint) if spec.entrypoint else None
    return engine.SandboxSpec(
        image=spec.image,
        workdir=spec.workdir or "/workspace",
        env=dict(spec.env),
        files=dict(spec.files),
        entrypoint=entrypoint,
        volumes=_volumes(spec),
        environment_dir=spec.provider_options.get("environment_dir"),
    )


def _apply_spec_overrides(cfg: engine.EcsFargateConfig, spec: SandboxSpec) -> engine.EcsFargateConfig:
    """Apply per-sandbox ``SandboxSpec`` requests (readiness/TTL/resources) onto the provider config.

    ``SandboxResources.cpu`` is in vCPUs; Fargate task CPU is in 1024-unit increments. GPU is not
    supported on Fargate.
    """
    overrides: dict[str, Any] = {}
    if spec.ready_timeout_s is not None:
        overrides["startup_timeout_sec"] = float(spec.ready_timeout_s)
    if spec.ttl_s is not None:
        overrides["max_task_lifetime_sec"] = int(spec.ttl_s)
    resources = spec.resources
    if not isinstance(resources, SandboxResources):
        resources = SandboxResources.from_mapping(resources)
    if resources.gpu:
        raise SandboxCreateError("ECS Fargate does not support GPU sandboxes (spec.resources.gpu)")
    if resources.cpu is not None:
        overrides["cpu"] = str(int(resources.cpu * 1024))
    if resources.memory_mib is not None:
        overrides["memory"] = str(int(resources.memory_mib))
    if resources.disk_gib is not None and resources.disk_gib < 0:
        raise SandboxCreateError("ECS Fargate disk_gib must be non-negative")
    # Fargate supplies 20 GiB when ephemeralStorage is omitted and accepts only
    # 21-200 GiB explicitly. The implicit default satisfies smaller requests.
    if resources.disk_gib is not None and resources.disk_gib > 20:
        overrides["ephemeral_storage_gib"] = math.ceil(resources.disk_gib)
    return replace(cfg, **overrides) if overrides else cfg


class EcsFargateProvider:
    """Run sandboxes as AWS ECS Fargate tasks behind an SSH sidecar."""

    # A borrower reconnects through the owner's tunnel, so only on the same host and as the same user.
    capabilities: ClassVar[SandboxCapabilities] = SandboxCapabilities(reconnect="same_host")

    name = "ecs_fargate"

    def __init__(self, **config: Any) -> None:
        self._cfg = engine_config_from_mapping(config)
        self._borrowed: list[engine.EcsFargateSandbox] = []

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        cfg = _apply_spec_overrides(self._cfg, spec)
        sandbox = engine.EcsFargateSandbox(_engine_spec(spec), ecs_config=cfg)
        try:
            await sandbox.start(outside_endpoints=_outside_endpoints(spec))
        except Exception as e:  # noqa: BLE001 — uniform create failure surface
            raise SandboxCreateError(f"ECS Fargate create failed: {e}") from e
        return SandboxHandle(
            sandbox_id=sandbox.task_arn or "",
            provider_name=self.name,
            raw=sandbox,
        )

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        """Share the owner's local exec-server forward with same-host Gym workers.

        The creator must stay alive to own the SSH tunnel. AWS credentials and
        SSH private keys are resolved from provider configuration, never from this descriptor.
        """
        sandbox: engine.EcsFargateSandbox = handle.raw
        port = sandbox.local_port
        if port is None or sandbox.exec_client is None or not sandbox.is_running:
            raise ValueError("ECS reconnect requires a running exec-server sandbox and live owner tunnel")
        return {
            "provider": self.name,
            "sandbox_id": handle.sandbox_id,
            "hostname": socket.gethostname(),
            "uid": os.getuid(),
            "exec_port": port,
            "exec_identity": sandbox.exec_identity,
            "cluster": self._cfg.cluster,
            "region": self._cfg.region,
            "image": sandbox.spec.image,
            "workdir": sandbox.spec.workdir,
        }

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        if (
            descriptor.get("provider") != self.name
            or descriptor.get("hostname") != socket.gethostname()
            or descriptor.get("uid") != os.getuid()
        ):
            raise ValueError("ECS reconnect requires the same host and UID as the owner tunnel")
        if descriptor.get("cluster") != self._cfg.cluster or descriptor.get("region") != self._cfg.region:
            raise ValueError("ECS reconnect requires the owner's cluster and region")
        port = descriptor.get("exec_port")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid ECS exec-server port")
        task_arn = descriptor.get("sandbox_id")
        if not isinstance(task_arn, str) or not task_arn:
            raise ValueError("Missing ECS task identity")
        identity = descriptor.get("exec_identity")
        if not isinstance(identity, str) or len(identity) != 32 or any(c not in string.hexdigits for c in identity):
            raise ValueError("Missing or invalid ECS exec-server identity; request a fresh owner descriptor")
        sandbox = await engine.EcsFargateSandbox.attach_exec_server(
            engine.SandboxSpec(image=descriptor["image"], workdir=descriptor.get("workdir")),
            ecs_config=self._cfg,
            task_arn=task_arn,
            port=port,
            sandbox_identity=identity,
        )
        self._borrowed.append(sandbox)
        return SandboxHandle(sandbox_id=task_arn, provider_name=self.name, raw=sandbox)

    async def exec(
        self,
        handle: SandboxHandle,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        command = require_shell_text(command, provider=self.name)
        sandbox: engine.EcsFargateSandbox = handle.raw
        result = await sandbox.exec(
            command,
            timeout_sec=180 if timeout_s is None else float(timeout_s),
            cwd=cwd,
            env=env,
            user=user,
        )
        return SandboxExecResult(
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.return_code,
        )

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        sandbox: engine.EcsFargateSandbox = handle.raw
        await sandbox.upload(Path(source_path), target_path)

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        sandbox: engine.EcsFargateSandbox = handle.raw
        await sandbox.download(source_path, Path(target_path))

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        sandbox: engine.EcsFargateSandbox = handle.raw
        return SandboxStatus.RUNNING if sandbox.is_running else SandboxStatus.STOPPED

    async def close(self, handle: SandboxHandle) -> None:
        sandbox: engine.EcsFargateSandbox = handle.raw
        if sandbox in self._borrowed:
            await sandbox.disconnect_exec_server()
            self._borrowed.remove(sandbox)
        else:
            await sandbox.stop()

    async def disconnect_handle(self, handle: SandboxHandle) -> None:
        """Release one borrowed connection while a shared provider stays in use."""
        sandbox: engine.EcsFargateSandbox = handle.raw
        if sandbox not in self._borrowed:
            raise ValueError("Only borrowed ECS handles can be disconnected")
        await sandbox.disconnect_exec_server()
        self._borrowed.remove(sandbox)

    async def aclose(self) -> None:
        for sandbox in list(self._borrowed):
            await sandbox.disconnect_exec_server()
            self._borrowed.remove(sandbox)


def engine_config_from_mapping(config: dict[str, Any]) -> engine.EcsFargateConfig:
    """Build an ``EcsFargateConfig`` from provider kwargs.

    When ``region`` is given but ``cluster`` is omitted, infrastructure is auto-discovered from SSM;
    explicit kwargs always win over SSM.
    """
    config = dict(config)
    region = config.get("region")
    cluster = config.get("cluster")
    ssm_project = config.get("ssm_project", engine.DEFAULT_SSM_PROJECT)

    ssm: dict[str, Any] = {}
    if region is not None and cluster is None:
        ssm = engine.resolve_ecs_config_from_ssm(region, ssm_project)

    def pick(key: str, default: Any = None) -> Any:
        val = config.get(key)
        if val is not None:
            return val
        return ssm.get(key, default)

    ssh_sidecar = _sidecar_config(config.get("ssh_sidecar"), ssm.get("ssh_sidecar", {}))

    return engine.EcsFargateConfig(
        region=region,
        cluster=pick("cluster", ""),
        subnets=config.get("subnets") or ssm.get("subnets", []),
        security_groups=config.get("security_groups") or ssm.get("security_groups", []),
        assign_public_ip=pick("assign_public_ip", True),
        task_definition=config.get("task_definition"),
        task_definition_family_prefix=config.get("task_definition_family_prefix", "ecs-sandbox"),
        image_template=config.get("image_template"),
        container_name=config.get("container_name", "main"),
        container_port=config.get("container_port"),
        cpu=str(config.get("cpu", "4096")),
        memory=str(config.get("memory", "8192")),
        ephemeral_storage_gib=config.get("ephemeral_storage_gib"),
        platform_version=config.get("platform_version"),
        execution_role_arn=pick("execution_role_arn"),
        task_role_arn=pick("task_role_arn"),
        extra_env=config.get("extra_env"),
        log_group=pick("log_group"),
        log_stream_prefix=config.get("log_stream_prefix"),
        max_task_lifetime_sec=config.get("max_task_lifetime_sec") or 14400,
        startup_timeout_sec=float(config.get("startup_timeout_sec", 300.0)),
        ssh_sidecar=ssh_sidecar,
        s3_bucket=pick("s3_bucket"),
        s3_prefix=config.get("s3_prefix"),
        ecr_repository=pick("ecr_repository"),
        environment_dir=config.get("environment_dir"),
        codebuild_project=config.get("codebuild_project"),
        codebuild_service_role=pick("codebuild_service_role"),
        codebuild_compute_type=config.get("codebuild_compute_type") or "BUILD_GENERAL1_MEDIUM",
        codebuild_build_timeout=config.get("codebuild_build_timeout") or 60,
        auto_mirror=config.get("auto_mirror", True),
        dockerhub_secret_arn=pick("dockerhub_secret_arn"),
        efs_filesystem_id=pick("efs_filesystem_id"),
        efs_access_point_id=pick("efs_access_point_id"),
        ssm_project=ssm_project,
    )


def _sidecar_config(yaml_sidecar: Any, ssm_ssh: dict[str, Any]) -> engine.SshSidecarConfig | None:
    if yaml_sidecar is not None:
        sc = dict(yaml_sidecar) if isinstance(yaml_sidecar, dict) else yaml_sidecar
        if isinstance(sc, engine.SshSidecarConfig):
            return sc
        pub = sc.get("public_key_secret_arn") or ssm_ssh.get("public_key_secret_arn", "")
        priv = sc.get("private_key_secret_arn") or ssm_ssh.get("private_key_secret_arn", "")
        if not pub or not priv:
            raise ValueError(
                "ssh_sidecar.public_key_secret_arn and ssh_sidecar.private_key_secret_arn "
                "are required (set explicitly or auto-discovered from SSM)."
            )
        return engine.SshSidecarConfig(
            sshd_port=sc.get("sshd_port", engine.DEFAULT_SSHD_PORT),
            ssh_ready_timeout_sec=sc.get("ssh_ready_timeout_sec", 300.0),
            public_key_secret_arn=pub,
            private_key_secret_arn=priv,
            image=sc.get("image"),
            exec_server_port=sc.get("exec_server_port", engine.DEFAULT_EXEC_SERVER_PORT),
        )
    if ssm_ssh.get("public_key_secret_arn") and ssm_ssh.get("private_key_secret_arn"):
        return engine.SshSidecarConfig(
            sshd_port=ssm_ssh.get("sshd_port", engine.DEFAULT_SSHD_PORT),
            public_key_secret_arn=ssm_ssh["public_key_secret_arn"],
            private_key_secret_arn=ssm_ssh["private_key_secret_arn"],
            exec_server_port=ssm_ssh.get("exec_server_port", engine.DEFAULT_EXEC_SERVER_PORT),
        )
    return None
