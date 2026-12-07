# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host execution leases shared by the native agent and its resources owner."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from nemo_gym.config import ModelServerRef
from nemo_gym.config.config_types import WORKSPACE_TRIAL_TOKEN_ENV
from responses_api_agents.wildclawbench_agent.data import digest, task_spec, verify_source, workspace_digest


class ExecutionConfig(BaseModel):
    source_root: str
    worker_python: str
    output_root: str
    model_server: ModelServerRef
    model_name: str
    context_window: int = Field(default=131072, gt=0)
    max_tokens: int = Field(default=8192, gt=0)
    thinking: str = "high"
    sandbox_runtime: str = "docker"
    judge_model: str = "openai/gpt-5.4"
    network_access: Literal["inherit"] = "inherit"

    @model_validator(mode="after")
    def validate_execution(self) -> ExecutionConfig:
        if self.context_window <= 4 * self.max_tokens:
            raise ValueError("Context must exceed four completion budgets for native compaction")
        if self.sandbox_runtime not in {"docker", "enroot"}:
            raise ValueError("sandbox_runtime must be docker or enroot")
        return self


def image_identity(config: ExecutionConfig) -> str:
    if config.sandbox_runtime == "enroot":
        return "sha256:" + digest(Path(config.source_root) / ".cache/wildclawbench-ubuntu_v1.3.sqsh")
    value = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", "wildclawbench-ubuntu:v1.3"],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    ).stdout.strip()
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", value):
        raise ValueError("Docker did not return an immutable sandbox image ID")
    return value


def episode_output(config: ExecutionConfig, key: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Invalid native execution key")
    root = Path(config.output_root).absolute()
    output = root / key
    if output.resolve().parent != root.resolve():
        raise ValueError("Native execution path escapes output root")
    return output


def episode_index(config: ExecutionConfig, capture_key: str) -> Path:
    """The latest Resources session for a capture route, including its attempt suffix."""
    return Path(config.output_root) / ".episodes" / (hashlib.sha256(capture_key.encode()).hexdigest() + ".json")


def publish_episode(config: ExecutionConfig, capture_key: str, key: str) -> None:
    """Publish only a fully initialized lease; a later run replaces the old route pointer."""
    episode_output(config, key)
    index = episode_index(config, capture_key)
    index.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(mode="w", dir=index.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump({"execution_key": key}, stream)
    try:
        temporary.replace(index)
    finally:
        temporary.unlink(missing_ok=True)


def execution_key_for_episode(config: ExecutionConfig, capture_key: str) -> str:
    key = json.loads(episode_index(config, capture_key).read_text())["execution_key"]
    if (episode_output(config, key) / "resources_closed.json").exists():
        raise ValueError("Native resources session is closed")
    return key


def read_lease(config: ExecutionConfig, key: str) -> dict:
    lease = json.loads((episode_output(config, key) / "lease.json").read_text())
    if lease["owner_host"] != socket.gethostname() or lease["execution"] != config.model_dump(mode="json"):
        raise ValueError("Native resources and agent must share one host, execution config and workspace")
    return lease


def create_lease(config: ExecutionConfig, key: str, metadata: dict, prompt: str, episode: dict, task: dict) -> Path:
    root = Path(config.source_root)
    verify_source(root)
    expected = task_spec(root, metadata["task_id"])
    expected_prompt = expected.pop("prompt")
    expected["workspace_sha256"] = workspace_digest(root, expected["workspace"])
    if expected != metadata or expected_prompt != prompt:
        raise ValueError("Prepared task, assets or actor prompt changed; prepare again")
    output = episode_output(config, key)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.chmod(0o700)
    lease = dict(
        execution=config.model_dump(mode="json"),
        owner_host=socket.gethostname(),
        metadata=metadata,
        prompt=prompt,
        episode_id=episode,
        task_id=task,
    )
    with (output / "lease.json").open("x") as stream:
        json.dump(lease, stream, indent=2)
    return output


def worker_environment(config: ExecutionConfig, output: Path) -> dict[str, str]:
    """Keep cache/home mounts away from the host's home directories."""
    env = dict(os.environ)
    env.pop(WORKSPACE_TRIAL_TOKEN_ENV, None)
    storage = output / "storage"
    for name, folder in {
        "XDG_CACHE_HOME": "cache",
        "XDG_CONFIG_HOME": "config",
        "XDG_DATA_HOME": "data",
        "XDG_STATE_HOME": "state",
        "HF_HOME": "huggingface",
        "UV_CACHE_DIR": "uv",
        "PIP_CACHE_DIR": "pip",
        "TMPDIR": "tmp",
        "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    }.items():
        directory = storage / folder
        directory.mkdir(parents=True, exist_ok=True)
        env[name] = str(directory)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PATH"] = f"{Path(config.worker_python).parent}:{env['PATH']}"
    env["DOCKER_IMAGE"] = "wildclawbench-ubuntu:v1.3"
    env["DOCKER_NETWORK_MODE"] = ""
    # Empty values also block native python-dotenv from restoring hidden overrides.
    for name in ("WILDCLAW_OPENCLAW_MODEL_PARAMS", "WILDCLAW_OPENCLAW_THINKING", "OPENCLAW_IMAGE_MODEL"):
        env[name] = ""
    env["JUDGE_MODEL"] = config.judge_model
    if config.sandbox_runtime == "enroot":
        commands = storage / "bin"
        commands.mkdir(parents=True, exist_ok=True)
        wrapper = commands / "docker"
        wrapper.write_text(
            "#!/bin/sh\nexec "
            + shlex.quote(config.worker_python)
            + ' -m responses_api_agents.wildclawbench_agent.enroot_docker "$@"\n'
        )
        wrapper.chmod(0o700)
        env["PATH"] = f"{commands}:{env['PATH']}"
        env["WILDCLAW_ROOT"] = config.source_root
        env["WILDCLAW_ENROOT_IMAGE"] = str(Path(config.source_root) / ".cache/wildclawbench-ubuntu_v1.3.sqsh")
        env["ENROOT_MOUNT_HOME"] = "n"
        for name, folder in {
            "WILDCLAW_ENROOT_STATE_DIR": "state",
            "ENROOT_CACHE_PATH": "cache",
            "ENROOT_DATA_PATH": "data",
            "ENROOT_RUNTIME_PATH": "runtime",
            "ENROOT_TEMP_PATH": "tmp",
            "ENROOT_CONFIG_PATH": "config",
        }.items():
            directory = storage / "enroot" / folder
            directory.mkdir(parents=True, exist_ok=True)
            env[name] = str(directory)
    return env
