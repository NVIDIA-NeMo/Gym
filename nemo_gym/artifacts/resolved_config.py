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
from nemo_gym.config.harness_version import SOURCE_REPOSITORIES, harness_version_field, harness_version_location
from nemo_gym.config.secret_utils import hide_secrets_in_container
from nemo_gym.utils.path_utils import resolved_config_path_for


def write_resolved_config(global_config_dict: Mapping[str, Any], output_fpath: Path) -> Path:
    """Save the run's config beside its rollouts file as `<stem>_resolved_config.yaml`.

    Secret-shaped values are masked and interpolations stay as `${...}` strings, so the file is
    safe to share and records what was asked for rather than what the environment resolved to.
    It replaces any earlier attempt's file atomically.
    """
    path = resolved_config_path_for(output_fpath)
    path.parent.mkdir(parents=True, exist_ok=True)
    container = (
        OmegaConf.to_container(global_config_dict, resolve=False)
        if isinstance(global_config_dict, DictConfig)
        else dict(global_config_dict)
    )
    masked = hide_secrets_in_container(container)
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


def _fabric_adapter(config: DictConfig, block: str | None) -> tuple[str | None, str | None]:
    # Search and task wrappers select a default adapter by name and can override it in agent_kwargs.
    settings = (config.get(block) or {}) if block else config
    return config.get("agent") if block else None, settings.get("adapter_id")


def record_deployed_harness_versions(
    requested_config: DictConfig, deployed_config: DictConfig, output_fpath: Path
) -> None:
    """Refresh the run artifact with the agent versions actually selected by the running supervisor."""
    snapshot = OmegaConf.to_container(requested_config, resolve=False)
    parser = GlobalConfigDictParser()
    requested = {instance.name: instance for instance in parser._agent_instances(requested_config)}
    for instance in parser._agent_instances(deployed_config):
        local = requested.get(instance.name)
        location = harness_version_location(instance.agent_type, instance.server_config)
        local_location = harness_version_location(local.agent_type, local.server_config) if local else None
        if location is None and local_location is None:
            continue
        same_adapter = local is not None and local.agent_type == instance.agent_type and local_location == location
        if same_adapter and location and location[0] == "nemo_fabric_agent":
            same_adapter = _fabric_adapter(local.server_config, location[1]) == _fabric_adapter(
                instance.server_config, location[1]
            )
        if not same_adapter:
            # Different adapters can require different launch settings. Copy the one actually deployed.
            snapshot[instance.name] = OmegaConf.to_container(deployed_config[instance.name], resolve=False)
        if location is None:
            continue
        agent, block = location
        deployed = instance.server_config
        saved = snapshot[instance.name][AGENT_SERVER_TYPE_KEY_NAME][instance.agent_type]
        if block is not None:
            deployed = deployed.get(block) or {}
            if not deployed and block not in saved:
                continue
            saved = saved.setdefault(block, {})
        version_field = harness_version_field(agent)
        assert version_field is not None
        fields = [version_field]
        if version_field == "hermes_version":
            fields.append("hermes_repo")
        elif agent in SOURCE_REPOSITORIES:
            fields.append("harness_repo")
        elif agent == "qwen_code_agent":
            fields.append("qwen_version")  # Older configurations use this alias.
        for field in fields:
            if field in deployed:
                saved[field] = deployed[field]
            else:
                saved.pop(field, None)
    write_resolved_config(snapshot, output_fpath)
