# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate harness version settings in native and wrapped agent configurations."""

import hashlib
import re
import shlex
from collections.abc import Mapping

from omegaconf import DictConfig


HERMES_REPOSITORY = "https://github.com/NousResearch/hermes-agent"
_VERSIONED_AGENTS = {"openclaw", "opencode", "hermes", "pi"}
_MODULE_NAMES = {f"responses_api_agents.{name}_agent.app": name for name in _VERSIONED_AGENTS}


def harness_version_target(agent: str, config: DictConfig) -> tuple[str, DictConfig]:
    """Identify which agent consumes the version selector, including inside task wrappers."""
    if agent == "pi_sandboxed_agent":
        return "pi_agent", config
    if agent in {"harness_agent", "harness_exa_search"}:
        name = config.get("agent")
    elif agent in {"anyswe_agent", "anyterminal_agent"}:
        name = _MODULE_NAMES.get(config.get("agent_server_module"))
    else:
        return agent, config
    kwargs = config.get("agent_kwargs")
    if name in _VERSIONED_AGENTS and isinstance(kwargs, DictConfig) and f"{name}_version" in kwargs:
        return f"{name}_agent", kwargs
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


def portable_harness_pin(agent: str, settings: Mapping[str, object]) -> tuple[str, dict[str, str]]:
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


def portable_agent_kwargs(
    module: str, settings: Mapping[str, object], *, runtime_dir: str, runtime_source: str
) -> dict[str, object]:
    """Use the selected portable OpenCode 2 binary for local calls inside the task sandbox."""
    kwargs = dict(settings)
    version = kwargs.get("opencode_version")
    # The auto installer verified this binary. Supplied bundles use the adapter's version-checked installer.
    if (
        runtime_source == "auto"
        and module == "responses_api_agents.opencode_agent.app"
        and isinstance(version, str)
        and version.startswith("2.")
        and kwargs.get("command", "opencode") == "opencode"
    ):
        kwargs["command"] = shlex.quote(f"{runtime_dir}/bin/opencode")
    return kwargs
