# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve an opt-in harness version once, before the supervisor starts its workers."""

import hashlib
import logging
import re
from pathlib import Path

import requests
from omegaconf import DictConfig, OmegaConf, open_dict
from packaging.version import InvalidVersion, Version

from nemo_gym.config.harness_version import (
    NPM_PACKAGES,
    PYTHON_PACKAGES,
    RELEASE_ENDPOINTS,
    SOURCE_REPOSITORIES,
    harness_version_field,
    harness_version_target,
    hermes_repository,
)
from nemo_gym.utils.release_metadata import GitHubMetadataUnavailable, get_release_metadata


LOG = logging.getLogger(__name__)
_HOST_NPM_CLI = {
    "claude_code_agent": "claude",
    "cline_agent": "cline",
    "codex_agent": "codex",
    "kilocode_agent": "kilo",
    "opencode_agent": "opencode",
    "pi_agent": "pi",
}
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?")
_SHA = re.compile(r"[0-9a-fA-F]{40}")


class _ReleaseNotFound(ValueError):
    """GitHub or npm returned HTTP 404 for this exact URL."""


def _lookup(url: str, key: str) -> str:
    try:
        response = get_release_metadata(url)
        response.raise_for_status()
        if key:
            value = response.json()
            for part in key.split("."):
                value = value[part]
        else:
            value = response.text.strip()
    except GitHubMetadataUnavailable as error:
        raise ValueError(
            f"Could not resolve harness version from {url}: {error}. "
            "Set an exact release (a full commit SHA for Hermes) to skip the lookup."
        ) from error
    except (requests.RequestException, KeyError, ValueError, TypeError) as error:
        if isinstance(error, requests.HTTPError) and error.response is not None and error.response.status_code == 404:
            raise _ReleaseNotFound(f"No harness release found at {url}") from error
        raise ValueError(f"Could not resolve harness version from {url}: {error}") from error
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing {key} in harness metadata from {url}")
    return value


def resolve_harness_version(agent: str, config: DictConfig) -> str | None:
    """Resolve latest in the adapter's installer field before serializing worker configs."""
    agent, config = harness_version_target(agent, config)
    field = harness_version_field(agent)
    if agent == "qwen_code_agent" and field not in config:
        field = "qwen_version"  # Input spelling used by older Gym configs.
    if field is None or (requested := config.get(field)) is None:
        return None
    if (
        config.get("harness_repo")
        and agent not in SOURCE_REPOSITORIES
        and agent not in ("hermes_agent", "hermes_sandboxed_agent")
    ):
        raise ValueError(f"{agent} installs published releases and does not support harness_repo")
    if not isinstance(requested, str):
        raise ValueError(f"{agent}: expected a quoted harness version or latest")

    requirement = None
    if agent in ("hermes_agent", "hermes_sandboxed_agent") or agent in SOURCE_REPOSITORIES:
        if agent in SOURCE_REPOSITORIES:
            repo_field = "harness_repo"
            repo = config.get(repo_field) or f"https://github.com/{SOURCE_REPOSITORIES[agent][0]}"
            if not isinstance(repo, str) or not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", repo):
                raise ValueError("Expected an HTTPS GitHub repository URL")
            repo = repo.removesuffix(".git")
        else:
            repo_field = "hermes_repo"
            repo = hermes_repository(config)
        api = repo.replace("https://github.com/", "https://api.github.com/repos/", 1)
        if requested == "latest":
            ref = "HEAD" if agent in SOURCE_REPOSITORIES else _lookup(f"{api}/releases/latest", "tag_name")
        else:
            ref = requested
        if _SHA.fullmatch(ref):
            resolved = ref.lower()
        else:
            if not (requested == "latest" and agent in SOURCE_REPOSITORIES) and not _VERSION.fullmatch(
                ref.removeprefix("v")
            ):
                raise ValueError(f"{field} must be a release, full Git commit SHA, or latest")
            tag = ref if requested == "latest" else f"v{ref.removeprefix('v')}"
            try:
                resolved = _lookup(f"{api}/commits/{tag}", "sha")
            except _ReleaseNotFound:
                # An explicit v-tag or the publisher's latest tag is exact. Forks can also publish numeric tags.
                if requested == "latest" or ref == tag:
                    raise
                tag = ref
                resolved = _lookup(f"{api}/commits/{tag}", "sha")
            if not _SHA.fullmatch(resolved):
                raise ValueError(f"Invalid Git commit for {repo} at {tag}")
        if agent == "hermes_agent":
            requirement = f"git+{repo}.git@{resolved}"
        with open_dict(config):
            config[repo_field] = repo
    elif agent in PYTHON_PACKAGES:
        resolved = requested
        if requested == "latest":
            package = PYTHON_PACKAGES[agent][1][0]
            resolved = _lookup(f"https://pypi.org/pypi/{package}/json", "info.version")
        try:
            resolved = str(Version(resolved))
        except InvalidVersion as error:
            raise ValueError(f"{agent}: expected an exact Python package version or latest") from error
    elif agent in NPM_PACKAGES and requested != "latest" and not _VERSION.fullmatch(requested):
        return None  # The native installer owns validation of exact pins and other supported npm specs.
    else:
        if agent in NPM_PACKAGES:
            registry = (
                config.get("npm_registry", "https://registry.npmjs.org")
                if agent == "copilot_agent"
                else "https://registry.npmjs.org"
            )
            package = NPM_PACKAGES[agent][1].replace("/", "%2f")
            url, key = f"{registry.rstrip('/')}/{package}/latest", "version"
        else:
            _, url, key = RELEASE_ENDPOINTS[agent]
        resolved = _lookup(url, key).removeprefix("v") if requested == "latest" else requested
        if agent == "pool_agent":
            resolved = resolved.removeprefix("v")
        if not _VERSION.fullmatch(resolved):
            raise ValueError(f"{agent}: expected an exact release or latest, got {resolved!r}")

    with open_dict(config):
        config[field] = f"v{resolved}" if agent == "pool_agent" else resolved
    LOG.info("%s harness version %s resolved to %s", agent, requested, requirement or resolved)
    return requirement


def python_harness_setup(agent: str, config: DictConfig, global_config: DictConfig) -> DictConfig:
    """Give a selected Python harness its own component venv and resolver overrides."""
    field = harness_version_field(agent)
    if (
        (agent not in PYTHON_PACKAGES and agent not in SOURCE_REPOSITORIES)
        or field is None
        or not (version := config.get(field))
    ):
        return global_config
    index_packages: list[str] = []
    if agent in SOURCE_REPOSITORIES:
        repo = config.harness_repo
        requirements = [
            f"{package} @ git+{repo}.git@{version}" + (f"#subdirectory={subdir}" if subdir else "")
            for package, subdir in SOURCE_REPOSITORIES[agent][1].items()
        ]
        key = hashlib.sha256("\n".join(requirements).encode()).hexdigest()
    else:
        index_packages = list(PYTHON_PACKAGES[agent][1])
        requirements = [f"{package}=={version}" for package in index_packages]
        # Keep registry releases separate from older caches that could contain a same-version Git fork.
        key = f"registry/{version}"
    root = Path(global_config.uv_venv_dir).absolute() / ".harness-versions" / key
    return OmegaConf.merge(
        global_config,
        {
            "uv_venv_dir": str(root),
            "harness_index_packages": index_packages,
            "head_server_deps": [*(global_config.get("head_server_deps") or ()), *requirements],
            "head_server_constraints": [*(global_config.get("head_server_constraints") or ()), *requirements],
        },
    )


def harness_environment(agent: str, config: DictConfig, *, hermes_source: str | None) -> dict[str, str]:
    """Set worker-local installer inputs for adapters whose runtime also has an environment interface."""
    if hermes_source:
        return {"HERMES_SPEC": hermes_source}
    field = harness_version_field(agent)
    version = config.get(field) if field else None
    if not version:
        return {}
    if agent in _HOST_NPM_CLI and _VERSION.fullmatch(version):
        return {"NEMO_GYM_SELECTED_NPM_CLI": _HOST_NPM_CLI[agent]}
    if agent == "mini_swe_agent":
        return {"NEMO_GYM_MINI_SWE_VERSION": version}
    if agent == "tau2":
        return {"NEMO_GYM_TAU2_BENCH_REPO_URL": config.harness_repo, "NEMO_GYM_TAU2_BENCH_REF": version}
    if agent == "nooa_agent":
        return {"NEMO_GYM_NOOA_SOURCE": f"{config.harness_repo}/archive/{version}.tar.gz"}
    return {}
