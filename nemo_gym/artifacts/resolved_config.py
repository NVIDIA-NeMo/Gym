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
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from nemo_gym.config.global_config import AGENT_SERVER_TYPE_KEY_NAME, GlobalConfigDictParser
from nemo_gym.config.harness_version import harness_version_location
from nemo_gym.config.secret_utils import hide_secrets_in_container
from nemo_gym.utils.path_utils import resolved_config_path_for


def write_resolved_config(global_config_dict: Mapping[str, Any], output_fpath: Path) -> Path:
    """Save the run's config beside its rollouts file as `<stem>_resolved_config.yaml`.

    Secret-shaped values are masked and interpolations stay as `${...}` strings, so the file is
    safe to share and records what was asked for rather than what the environment resolved to.
    It replaces any earlier attempt's file atomically.
    """
    if isinstance(global_config_dict, DictConfig):
        GlobalConfigDictParser().requested_harness_commits(global_config_dict)
    path = resolved_config_path_for(output_fpath)
    path.parent.mkdir(parents=True, exist_ok=True)
    container = (
        OmegaConf.to_container(global_config_dict, resolve=False)
        if isinstance(global_config_dict, DictConfig)
        else dict(global_config_dict)
    )
    masked = hide_secrets_in_container(container)
    # The snapshot precedes server startup. Record the InferenceProviderConfig
    # defaults here without resolving interpolations or changing the live config.
    for server in masked.values():
        models = server.get("responses_api_models") if isinstance(server, dict) else None
        provider = models.get("inference_provider") if isinstance(models, dict) else None
        if isinstance(provider, dict):
            provider.setdefault("uses_reasoning_parser", False)
            provider.setdefault("uses_interleaved_reasoning", True)
    text = OmegaConf.to_yaml(OmegaConf.create(masked))
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def record_deployed_harness_versions(
    requested_config: DictConfig, deployed_config: DictConfig, output_fpath: Path
) -> None:
    """Refresh the run artifact with the agent versions actually selected by the running supervisor."""
    write_resolved_config(deployed_harness_config(requested_config, deployed_config), output_fpath)


def deployed_harness_config(requested_config: DictConfig, deployed_config: DictConfig) -> dict[str, object]:
    """Check explicit source pins before opening a run and prepare its shareable deployment snapshot."""
    snapshot = OmegaConf.to_container(requested_config, resolve=False)
    parser = GlobalConfigDictParser()
    requested = {instance.name: instance for instance in parser._agent_instances(requested_config)}
    deployed_agents = parser._agent_instances(deployed_config)
    running = {(instance.name, instance.agent_type): instance.server_config for instance in deployed_agents}
    for (name, agent), source in parser.requested_harness_commits(requested_config).items():
        build = running.get((name, agent), {}).get("harness_build")
        if not build or (build.repo, build.commit) != source:
            raise ValueError(f"Restart {name} with the requested build {source[0]}@{source[1]}")
    for instance in deployed_agents:
        local = requested.get(instance.name)
        location = harness_version_location(instance.agent_type, instance.server_config)
        local_location = harness_version_location(local.agent_type, local.server_config) if local else None
        if location is None and local_location is None:
            continue
        if local is None or local.agent_type != instance.agent_type or local_location != location:
            # Different adapters can require different launch settings. Copy the one actually deployed.
            snapshot[instance.name] = OmegaConf.to_container(deployed_config[instance.name], resolve=False)
        if location is None:
            continue
        name, block = location
        deployed = instance.server_config
        saved = snapshot[instance.name][AGENT_SERVER_TYPE_KEY_NAME][instance.agent_type]
        if block is not None:
            deployed = deployed.get(block) or {}
            if not deployed and block not in saved:
                continue
            saved = saved.setdefault(block, {})
        if name in {"openclaw", "opencode"}:
            saved.pop("harness_build", None)
            if build := deployed.get("harness_build"):
                saved["harness_build"] = {key: build[key] for key in ("commit", "version", "sha256")}
        for field in (f"{name}_version", f"{name}_repo") if name != "pi" else ("pi_version",):
            if field in deployed:
                saved[field] = deployed[field]
            else:
                saved.pop(field, None)
    return snapshot
