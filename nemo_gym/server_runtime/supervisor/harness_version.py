# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve an opt-in harness version once, before the supervisor starts its workers."""

import logging
import re

import requests
from omegaconf import DictConfig, open_dict

from nemo_gym.config.harness_version import harness_commit_source, harness_version_target, hermes_repository
from nemo_gym.server_runtime.supervisor.harness_build import build_harness
from nemo_gym.utils.release_metadata import GitHubMetadataUnavailable, get_release_metadata


LOG = logging.getLogger(__name__)
# OpenCode publishes two release lines. The release marked latest by its upstream
# repository determines which adapter runs, just as an explicit version does.
_RELEASES = {
    "opencode_agent": (
        "opencode_version",
        "https://api.github.com/repos/anomalyco/opencode/releases/latest",
        "tag_name",
    ),
    "openclaw_agent": ("openclaw_version", "https://registry.npmjs.org/openclaw/latest", "version"),
    "pi_agent": ("pi_version", "https://registry.npmjs.org/@earendil-works%2fpi-coding-agent/latest", "version"),
}
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?")
_SHA = re.compile(r"[0-9a-fA-F]{40}")


class _ReleaseNotFound(ValueError):
    """GitHub or npm returned HTTP 404 for this exact URL."""


def _lookup(url: str, key: str) -> str:
    try:
        response = get_release_metadata(url)
        response.raise_for_status()
        value = response.json()[key]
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


def _resolve_build(name: str, config: DictConfig, repo: str, commit: str, global_config: DictConfig | None) -> None:
    if global_config is None:
        raise ValueError(f"Building {name} requires the supervisor's sandbox configuration")
    build = build_harness(name, repo, commit, settings=config, global_config=global_config)
    # Keep the SHA for interpolations and supervisor startup retries. Only the worker needs the CLI version.
    with open_dict(config):
        config[f"{name}_version"] = commit
        config[f"{name}_repo"] = repo
        config.harness_build = build.model_dump()
    LOG.info("%s %s@%s built as %s (SHA-256 %s)", name, repo, commit, build.version, build.sha256)


def resolve_harness_version(agent: str, config: DictConfig, *, global_config: DictConfig | None = None) -> str | None:
    """Set the installer's concrete version. Return the source to pass to the Hermes worker, if selected."""
    entrypoint = agent
    agent, config = harness_version_target(agent, config)
    if agent == "hermes_agent":
        field = "hermes_version"
    elif agent in _RELEASES:
        field = _RELEASES[agent][0]
    else:
        return None
    requested = config.get(field)
    name = agent.removesuffix("_agent")
    if source := harness_commit_source(name, config):
        if entrypoint != agent:
            raise ValueError(f"Use {agent} directly for a Git commit. {entrypoint} installs releases only.")
        _resolve_build(name, config, *source, global_config)
        return None
    if requested is None or (agent != "hermes_agent" and requested != "latest"):
        return None
    if not isinstance(requested, str):
        raise ValueError(f"{agent}: expected a quoted harness version or latest")

    requirement = None
    if agent == "hermes_agent":
        repo = hermes_repository(config)
        api = repo.replace("https://github.com/", "https://api.github.com/repos/", 1)
        ref = _lookup(f"{api}/releases/latest", "tag_name") if requested == "latest" else requested
        if _SHA.fullmatch(ref):
            resolved = ref.lower()
        else:
            if not _VERSION.fullmatch(ref.removeprefix("v")):
                raise ValueError("hermes_version must be a release, full Git commit SHA, or latest")
            tag = ref if requested == "latest" else f"v{ref.removeprefix('v')}"
            try:
                resolved = _lookup(f"{api}/commits/{tag}", "sha")
            except _ReleaseNotFound:
                # Forks sometimes publish bare numeric tags. An explicit v-tag or a publisher's latest tag is exact.
                if requested == "latest" or ref == tag:
                    raise
                tag = ref
                resolved = _lookup(f"{api}/commits/{tag}", "sha")
            if not _SHA.fullmatch(resolved):
                raise ValueError(f"Invalid Git commit for {repo} at {tag}")
        requirement = f"git+{repo}.git@{resolved}"
    else:
        _, url, key = _RELEASES[agent]
        resolved = _lookup(url, key).removeprefix("v")
        if not _VERSION.fullmatch(resolved):
            raise ValueError(f"{agent}: expected an exact release or latest, got {resolved!r}")

    with open_dict(config):
        config[field] = resolved
    LOG.info("%s harness version %s resolved to %s", agent, requested, requirement or resolved)
    return requirement
