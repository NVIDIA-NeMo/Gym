# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The settings a Harbor preparation reads from a configuration, read the same way by every caller.

`gym eval run`, `gym eval prepare` and `gym dataset validate` read them from the configuration their command line
names; the in-process API (`nemo_gym.environment.in_process`) reads them from the benchmark's config with `env.yaml`
and the caller's overrides on top. Each caller hands the readers a `SettingsSource`, so the callers cannot disagree
about which key a setting comes from or what an unset or malformed one means.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.config.global_config import ALLOW_UNSUPPORTED_PAIRING_KEY_NAME, pairing_override_enabled
from nemo_gym.data.tasks.harbor.build_options import BUILDS_KEY, BuildOptions, _merged_cli_config, select_resolved
from nemo_gym.data.tasks.harbor.compose_overlay import HarborComposeOverlay
from nemo_gym.data.tasks.harbor.materialize import ENVIRONMENT_SERVER_IMPL, ENVIRONMENT_SERVER_INSTANCE
from nemo_gym.data.tasks.harbor.prepare import resolve_sandbox_config
from nemo_gym.data.tasks.harbor.registry import credentials_for_image_prefixes
from nemo_gym.sandbox.compose_config import deployment_platform
from nemo_gym.sandbox.config import (
    SANDBOX_BLOCK_RESERVED_KEYS,
    SANDBOX_BLOCK_VOLUME_SOURCES_KEY,
    validate_volume_sources,
)
from nemo_gym.sandbox.providers.base import PRIVILEGED_SETTING


# The top-level block the Harbor environment server reads its provider from by default (`sandbox_provider`).
SANDBOX_BLOCK_KEY = "sandbox"


# Where the server's settings sit in the configuration a command names: the shipped environment server instance
# every run config inherits from. `gpu_sandbox_provider` names the block GPU-declaring tasks and GPU sidecars run
# on; `sandbox_provider_options.platform` ({os, arch}) is the platform a service's `platform` must match.
HARBOR_SERVER_KEY = f"{ENVIRONMENT_SERVER_INSTANCE}.environment_servers.{ENVIRONMENT_SERVER_IMPL}"


GPU_SANDBOX_PROVIDER_KEY = f"{HARBOR_SERVER_KEY}.gpu_sandbox_provider"


SANDBOX_PROVIDER_OPTIONS_KEY = f"{HARBOR_SERVER_KEY}.sandbox_provider_options"


# The job-level Compose overlay (extra Compose files, MCP entries, prompt template), read at prepare so the
# overlay's images are recorded and its merge checked with the tasks', exactly as the server reads it at seed.
COMPOSE_OVERLAY_KEY = f"{HARBOR_SERVER_KEY}.compose_overlay"


# The sandbox provider block's image credentials (OpenSandbox's `images.auth`: image prefix to username and
# password), the one place a deployment names registry credentials; prepare reads private images with the same.
SANDBOX_IMAGES_AUTH_KEY = "images.auth"


@dataclass(frozen=True)
class SettingsSource:
    """Where a caller's configuration is read from.

    `select` returns the resolved node at a dotted key (a scalar as it is, None when absent); only that node's own
    interpolations are evaluated, and one that does not resolve is a configuration error. `block_keys` returns the
    keys of a block without resolving its values, so a provider's credentials are not needed to find which provider
    it names; None when the block is absent or not a mapping.
    """

    select: Callable[[str], Any]
    block_keys: Callable[[str], Sequence[str] | None]


def config_source(config: Any) -> SettingsSource:
    """A source over a merged, unresolved configuration (`build_options.merged_config`)."""

    def block_keys(block_key: str) -> list[str] | None:
        block = OmegaConf.select(config, block_key, throw_on_resolution_failure=False)
        return list(block.keys()) if block is not None and hasattr(block, "keys") else None

    return SettingsSource(lambda key: select_resolved(config, key), block_keys)


def command_line_source(overrides: list[str], sandbox: str | None) -> SettingsSource:
    """A source over the configuration a command line names: the `--sandbox` provider file (when given), the files
    its `+config_paths` tokens name, `env.yaml` and its `+`/`++` overrides, merged as the global config merges them."""
    files = [resolve_sandbox_config(sandbox)] if sandbox is not None else []
    return config_source(_merged_cli_config(overrides, files))


def preparation_settings(source: SettingsSource) -> dict[str, Any]:
    """The keyword arguments of :func:`~nemo_gym.data.tasks.harbor.prepare.prepare_target` that the configuration
    decides: the `builds:` block, the sandbox providers and what they can apply, mount or start privileged, the
    registry credentials, and the Compose overlay.

    `gym eval run`, `gym eval prepare`, `gym dataset validate` and the in-process API prepare a target with the same
    settings, so each passes these along with what is its own (selection, output folder, rows file, agent).
    """
    return {
        "build": build_options(source),
        "sandbox_provider": sandbox_provider(source),
        "gpu_sandbox_provider": gpu_sandbox_provider(source),
        "compose_platform": compose_platform(source),
        "volume_sources": volume_sources(source),
        "gpu_volume_sources": gpu_volume_sources(source),
        "shared_storage": shared_storage(source),
        "gpu_shared_storage": gpu_shared_storage(source),
        "allow_privileged": allow_privileged(source),
        "gpu_allow_privileged": gpu_allow_privileged(source),
        "compose_overlay": compose_overlay(source),
        "registry_credentials": registry_credentials(source),
    }


def build_options(source: SettingsSource) -> BuildOptions:
    """The `builds:` block applied over the defaults (:meth:`BuildOptions.from_config`)."""
    return BuildOptions.from_config({BUILDS_KEY: source.select(BUILDS_KEY)})


def block_provider_name(source: SettingsSource, block_key: str) -> str | None:
    """The provider name a top-level sandbox block carries, read from its keys alone (never its values)."""
    keys = source.block_keys(block_key)
    if keys is None:
        return None
    providers = [str(key) for key in keys if key not in SANDBOX_BLOCK_RESERVED_KEYS]
    return providers[0] if len(providers) == 1 else None


def sandbox_provider(source: SettingsSource) -> str | None:
    """The provider name (`opensandbox`, `docker`, ...) of the `sandbox:` block, read from its keys alone, so
    provider credentials are not needed for it. Prepare checks each Compose task's `tmpfs`, `ulimits`, `sysctls` and
    `security_opt` against this provider's capabilities. None when no block names one provider: the check then runs
    at seed, against the live provider."""
    return block_provider_name(source, SANDBOX_BLOCK_KEY)


def gpu_block(source: SettingsSource) -> str | None:
    """The block GPU-declaring tasks and GPU sidecars run on (`GPU_SANDBOX_PROVIDER_KEY`), None when unset."""
    block = source.select(GPU_SANDBOX_PROVIDER_KEY)
    if block is None:
        return None
    if not isinstance(block, str) or not block:
        raise ValueError(f"`{GPU_SANDBOX_PROVIDER_KEY}` must name a top-level sandbox block; got {block!r}")
    return block


def gpu_sandbox_provider(source: SettingsSource) -> str | None:
    """The provider name of the GPU block, read like :func:`sandbox_provider`. None when no GPU block is set (every
    service is then checked against the `sandbox:` block) or the block does not name one provider."""
    block = gpu_block(source)
    return None if block is None else block_provider_name(source, block)


def pairing_override(source: SettingsSource) -> bool:
    """Whether the run waives the agent admission checks: `allow_unsupported_pairing` (the CLI's
    `--allow-unsupported-pairing`) or `NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING`, read as the collector's pairing guard at
    dispatch reads it (:func:`~nemo_gym.config.global_config.pairing_override_enabled`), so the early admission check
    of `prepare_target` and the guard agree on one explicit override."""
    block = source.select(ALLOW_UNSUPPORTED_PAIRING_KEY_NAME)
    return pairing_override_enabled(OmegaConf.create({ALLOW_UNSUPPORTED_PAIRING_KEY_NAME: block}))


def compose_platform(source: SettingsSource) -> str:
    """The platform a Compose service's `platform` must match: the environment server's
    `sandbox_provider_options.platform` (`{os, arch}`), else linux/amd64, as the server reads it at seed
    (`deployment_platform`). Only the `platform` subkey is selected and resolved: the sibling options are not needed
    at prepare, and the server's own configuration validation names a malformed block at dispatch."""
    platform = source.select(f"{SANDBOX_PROVIDER_OPTIONS_KEY}.platform")
    return deployment_platform({"platform": platform} if platform is not None else None)


def compose_overlay(source: SettingsSource) -> HarborComposeOverlay | None:
    """The environment server's `compose_overlay` block, validated as the server validates it, or None when the block
    is absent, null or configures nothing. Prepare merges its files onto every task's Compose document and records
    their images, so the document the server starts is the one prepare checked; a block that does not validate is a
    :class:`ValueError`."""
    block = source.select(COMPOSE_OVERLAY_KEY)
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(
            f"`{COMPOSE_OVERLAY_KEY}` must be a mapping (files, mcp_servers, prompt_template); got {block!r}"
        )
    try:
        overlay = HarborComposeOverlay.model_validate(block)
    except ValidationError as exc:
        raise ValueError(f"`{COMPOSE_OVERLAY_KEY}`: {exc}") from exc
    return overlay if overlay.configured else None


def block_volume_sources(source: SettingsSource, block: str) -> dict[str, str] | None:
    sources = source.select(f"{block}.{SANDBOX_BLOCK_VOLUME_SOURCES_KEY}")
    if sources is None:
        return None
    return validate_volume_sources(sources, f"the `{block}:` block")


def volume_sources(source: SettingsSource) -> dict[str, str] | None:
    """The `volume_sources` of the `sandbox:` block, for checking Compose volumes at prepare. None when none is
    configured: prepare then reports every external volume and foreign bind mount as unmapped."""
    return block_volume_sources(source, SANDBOX_BLOCK_KEY)


def gpu_volume_sources(source: SettingsSource) -> dict[str, str] | None:
    """The `volume_sources` of the GPU block. None when no GPU block is set (every task is then checked against the
    `sandbox:` block); an empty mapping when the block is set but carries none, which is what the server resolves
    such a task against."""
    block = gpu_block(source)
    return None if block is None else block_volume_sources(source, block) or {}


def block_shared_storage(source: SettingsSource, block: str) -> bool | None:
    provider = block_provider_name(source, block)
    if provider is None:
        return None
    return bool(source.select(f"{block}.{provider}.shared_storage.host_path"))


def shared_storage(source: SettingsSource) -> bool | None:
    """Whether the `sandbox:` block's provider configures shared storage (OpenSandbox's `shared_storage.host_path`),
    for checking Compose named volumes and shared logs binds at prepare. None when the block names no single
    provider (the adapter then decides at seed)."""
    return block_shared_storage(source, SANDBOX_BLOCK_KEY)


def gpu_shared_storage(source: SettingsSource) -> bool | None:
    """:func:`shared_storage` for the GPU block; None when no GPU block is set."""
    block = gpu_block(source)
    return None if block is None else block_shared_storage(source, block)


def block_allow_privileged(source: SettingsSource, block: str) -> bool | None:
    provider = block_provider_name(source, block)
    if provider is None:
        return None
    # Absent is off. `select` reads an absent key and a configured null alike, so the provider block's keys tell
    # them apart: the provider rejects anything but a boolean, so a configured null or a quoted "true" is a
    # configuration error, not a refusal.
    if PRIVILEGED_SETTING not in (source.block_keys(f"{block}.{provider}") or ()):
        return False
    key = f"{block}.{provider}.{PRIVILEGED_SETTING}"
    value = source.select(key)
    if not isinstance(value, bool):
        raise ValueError(f"`{key}` must be true or false; got {value!r}")
    return value


def allow_privileged(source: SettingsSource) -> bool | None:
    """Whether the `sandbox:` block allows privileged sandboxes, for checking a Compose service's `privileged: true`
    at prepare: its one provider's `allow_privileged` (`PRIVILEGED_SETTING`). None when the block names no single
    provider (the adapter then decides at seed); otherwise whether the setting is `true`, as the provider reads it,
    False when absent. A configured value that is not a boolean, `null` included, raises :class:`ValueError` naming
    the key, as the provider would refuse it."""
    return block_allow_privileged(source, SANDBOX_BLOCK_KEY)


def gpu_allow_privileged(source: SettingsSource) -> bool | None:
    """:func:`allow_privileged` for the GPU block; None when no GPU block is set."""
    block = gpu_block(source)
    return None if block is None else block_allow_privileged(source, block)


def registry_credentials(source: SettingsSource) -> dict[str, tuple[str, str]]:
    """The `sandbox:` block's `images.auth` (what the provider pulls private images with at seed) in the registry
    client's prefix-keyed form (:func:`~nemo_gym.data.tasks.harbor.registry.credentials_for_image_prefixes`). Empty
    when no block names a provider or the block has no `images.auth`: prepare then reads registries anonymously. A
    malformed block is a :class:`ValueError` naming the key."""
    provider = sandbox_provider(source)
    if provider is None:
        return {}
    key = f"{SANDBOX_BLOCK_KEY}.{provider}.{SANDBOX_IMAGES_AUTH_KEY}"
    return credentials_for_image_prefixes(source.select(key), key)


# The readers by the names `nemo_gym.cli.eval` has always exported, over the configuration a command line names.


def sandbox_provider_from_overrides(overrides: list[str], sandbox: str | None) -> str | None:
    return sandbox_provider(command_line_source(overrides, sandbox))


def gpu_sandbox_provider_from_overrides(overrides: list[str], sandbox: str | None) -> str | None:
    return gpu_sandbox_provider(command_line_source(overrides, sandbox))


def registry_credentials_from_overrides(overrides: list[str], sandbox: str | None) -> dict[str, tuple[str, str]]:
    return registry_credentials(command_line_source(overrides, sandbox))


def pairing_override_from_overrides(overrides: list[str]) -> bool:
    return pairing_override(command_line_source(overrides, None))


def compose_platform_from_overrides(overrides: list[str]) -> str:
    return compose_platform(command_line_source(overrides, None))


def compose_overlay_from_overrides(overrides: list[str]) -> HarborComposeOverlay | None:
    return compose_overlay(command_line_source(overrides, None))


def volume_sources_from_overrides(overrides: list[str], sandbox: str | None) -> dict[str, str] | None:
    return volume_sources(command_line_source(overrides, sandbox))


def gpu_volume_sources_from_overrides(overrides: list[str], sandbox: str | None) -> dict[str, str] | None:
    return gpu_volume_sources(command_line_source(overrides, sandbox))


def shared_storage_from_overrides(overrides: list[str], sandbox: str | None) -> bool | None:
    return shared_storage(command_line_source(overrides, sandbox))


def gpu_shared_storage_from_overrides(overrides: list[str], sandbox: str | None) -> bool | None:
    return gpu_shared_storage(command_line_source(overrides, sandbox))


def allow_privileged_from_overrides(overrides: list[str], sandbox: str | None) -> bool | None:
    return allow_privileged(command_line_source(overrides, sandbox))


def gpu_allow_privileged_from_overrides(overrides: list[str], sandbox: str | None) -> bool | None:
    return gpu_allow_privileged(command_line_source(overrides, sandbox))


def _block_provider_name(overrides: list[str], sandbox: str | None, block_key: str) -> str | None:
    return block_provider_name(command_line_source(overrides, sandbox), block_key)


def _block_volume_sources(overrides: list[str], sandbox: str | None, block: str) -> dict[str, str] | None:
    return block_volume_sources(command_line_source(overrides, sandbox), block)


def _block_shared_storage(overrides: list[str], sandbox: str | None, block: str) -> bool | None:
    return block_shared_storage(command_line_source(overrides, sandbox), block)
