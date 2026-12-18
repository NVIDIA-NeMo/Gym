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

"""Locate harness version settings in native and wrapped agent configurations."""

import hashlib
import re
import shlex
from collections.abc import Mapping

from omegaconf import DictConfig


HERMES_REPOSITORY = "https://github.com/NousResearch/hermes-agent"
_VERSIONED_AGENTS = {"openclaw", "opencode", "hermes", "pi"}
_MODULE_NAMES = {f"responses_api_agents.{name}_agent.app": name for name in _VERSIONED_AGENTS}


def harness_version_location(agent: str, config: DictConfig) -> tuple[str, str | None] | None:
    """Identify the versioned harness and the optional child block that holds its settings."""
    if agent in {"harness_agent", "harness_exa_search"}:
        name, block = config.get("agent"), "agent_kwargs"
    elif agent in {"anyswe_agent", "anyterminal_agent"}:
        name, block = _MODULE_NAMES.get(config.get("agent_server_module")), "agent_kwargs"
    else:
        name, block = "pi" if agent == "pi_sandboxed_agent" else agent.removesuffix("_agent"), None
    return (name, block) if name in _VERSIONED_AGENTS else None


def harness_version_target(agent: str, config: DictConfig) -> tuple[str, DictConfig]:
    """Identify which agent consumes the version selector, including inside task wrappers."""
    if location := harness_version_location(agent, config):
        name, block = location
        settings = config if block is None else config.get(block)
        if isinstance(settings, DictConfig):
            return f"{name}_agent", settings
    return agent, config


def hermes_repository(settings: Mapping[str, object]) -> str:
    """Return the HTTPS GitHub repository whose Hermes release is selected."""
    repo = settings.get("hermes_repo") or HERMES_REPOSITORY
    if not isinstance(repo, str) or not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", repo):
        raise ValueError("hermes_repo must be an HTTPS GitHub repository URL")
    return repo.removesuffix(".git")


def hermes_source_spec(settings: Mapping[str, object]) -> str | None:
    """Return the source selected by the supervisor for the Hermes worker or its portable installer."""
    revision = settings.get("hermes_version")
    if revision is None:
        return None
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Resolve hermes_version to a commit before starting the worker")
    return f"git+{hermes_repository(settings)}.git@{revision}"


def agent_bundle_pin(agent: str, settings: Mapping[str, object]) -> tuple[str, dict[str, str]]:
    """Return a cache directory suffix and installer environment for a versioned portable bundle."""
    name = agent.removesuffix("_agent")
    version = settings.get(f"{name}_version")
    if name not in _VERSIONED_AGENTS or not isinstance(version, str) or not version:
        return "", {}
    if name == "hermes":
        source = hermes_source_spec(settings)
        assert source is not None
        version = source
        env = {"HERMES_SPEC": source}
    elif name == "openclaw":
        env = {"OPENCLAW_SPEC": f"openclaw@{version}"}
    else:
        env = {f"{name.upper()}_VERSION": version}
    # Legacy Pi settings also accept npm specs, which may contain path separators.
    return "_" + hashlib.sha256(version.encode()).hexdigest()[:16], env


def agent_launch_settings(
    module: str, settings: Mapping[str, object], *, runtime_dir: str, runtime_source: str
) -> tuple[dict[str, object], dict[str, str]]:
    """Return agent kwargs and the environment to set before the task process imports the agent."""
    kwargs = dict(settings)
    env: dict[str, str] = {}
    name = _MODULE_NAMES.get(module)
    version = kwargs.get("opencode_version")
    if name == "hermes" and (source := hermes_source_spec(settings)):
        env["HERMES_SPEC"] = source
    elif (
        name == "opencode"
        and runtime_source == "auto"
        and isinstance(version, str)
        and version.startswith("2.")
        and kwargs.get("command", "opencode") == "opencode"
    ):
        # The auto installer verified this binary. Supplied bundles use the adapter's version-checked installer.
        kwargs["command"] = shlex.quote(f"{runtime_dir}/bin/opencode")
    return kwargs, env
