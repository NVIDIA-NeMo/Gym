# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate harness version settings in native and wrapped agent configurations."""

from __future__ import annotations

import hashlib
import re
import shlex
from collections.abc import Mapping

from omegaconf import DictConfig
from pydantic import BaseModel, Field


HERMES_REPOSITORY = "https://github.com/NousResearch/hermes-agent"
_REPOSITORIES = {
    "opencode": "https://github.com/anomalyco/opencode",
    "openclaw": "https://github.com/openclaw/openclaw",
}
_VERSIONED_AGENTS = {"openclaw", "opencode", "hermes", "pi"}
_MODULE_NAMES = {f"responses_api_agents.{name}_agent.app": name for name in _VERSIONED_AGENTS}


class HarnessBuild(BaseModel, frozen=True):
    """A source build that the supervisor has prepared for delivery to task sandboxes."""

    repo: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9]+)?$")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @staticmethod
    def runtime_version(*, name: str, repo: str | None, version: str, build: HarnessBuild | None) -> str | None:
        """Return the worker's package version, the pending SHA before resolution, or None for a release."""
        if build:
            if build.repo != repo or version not in (build.commit, build.version):
                raise ValueError(f"Build does not match {name}_repo and {name}_version")
            return build.version
        if re.fullmatch(r"[0-9a-fA-F]{40}", version):
            return version
        if repo is not None:
            raise ValueError(f"{name}_repo requires a full Git commit SHA in {name}_version")
        return None

    @property
    def response_metadata(self) -> dict[str, str]:
        """Identify the exact build on each sandbox response, even outside its run directory."""
        return {"harness_repo": self.repo, "harness_commit": self.commit, "harness_sha256": self.sha256}

    @property
    def cache_key(self) -> str:
        """Separate builds even when their package versions or output bytes agree."""
        return hashlib.sha256(f"{self.repo}@{self.commit}:{self.sha256}".encode()).hexdigest()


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


def harness_commit_source(name: str, config: Mapping[str, object]) -> tuple[str, str] | None:
    """Return the repository and full commit requested for a sandbox-built CLI, or None for a release."""
    if name not in _REPOSITORIES:
        return None
    requested, repo = config.get(f"{name}_version"), config.get(f"{name}_repo")
    if not isinstance(requested, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", requested):
        if repo is not None or config.get("harness_build") or re.fullmatch(r"[0-9a-fA-F]+", str(requested)):
            raise ValueError(f"{name}_repo requires a full 40-character Git commit SHA in {name}_version")
        return None
    if repo is None:
        repo = _REPOSITORIES[name]
    if not isinstance(repo, str) or not re.fullmatch(r"https://github\.com/[a-zA-Z0-9-]+/[\w-][\w.-]*", repo):
        raise ValueError(f"{name}_repo must be an HTTPS GitHub repository URL")
    return repo.removesuffix(".git"), requested.lower()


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
