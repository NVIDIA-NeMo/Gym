# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider registration utilities.

Providers can be made available three ways, in lookup precedence order:

1. ``register_provider(name, cls)`` — explicit in-process registration.
2. Built-in loaders shipped with NeMo Gym (e.g. ``opensandbox``).
3. Python entry points in the ``nemo_gym.sandbox_providers`` group, so a separate
   package can publish a provider that becomes available on install. Declare one
   in that package's ``pyproject.toml``::

       [project.entry-points."nemo_gym.sandbox_providers"]
       my_provider = "my_pkg.provider:MyProvider"

On name collisions: two entry points sharing a name raise (selection would be
nondeterministic); an entry point shadowed by a higher-precedence built-in or
registered provider is warned and ignored.
"""

import logging
from collections.abc import Callable, Mapping
from importlib.metadata import EntryPoint, entry_points
from typing import Any, TypeAlias

from nemo_gym.sandbox.providers.base import SandboxProvider, SupportsSandboxNetwork


LOGGER = logging.getLogger(__name__)

ProviderClass: TypeAlias = type[SandboxProvider]
ProviderLoader: TypeAlias = Callable[[], ProviderClass]

ENTRY_POINT_GROUP = "nemo_gym.sandbox_providers"

_PROVIDER_REGISTRY: dict[str, ProviderClass] = {}
_BUILTIN_PROVIDER_LOADERS: dict[str, ProviderLoader] = {}
_ENTRY_POINT_LOADERS: dict[str, ProviderLoader] | None = None


def _entry_point_dist_name(ep: EntryPoint) -> str:
    dist = getattr(ep, "dist", None)
    return getattr(dist, "name", None) or "<unknown distribution>"


def _entry_point_loaders() -> dict[str, ProviderLoader]:
    """Discover provider loaders from installed entry points (cached).

    Raises if two distributions publish the same provider name, since lookup
    would otherwise pick one nondeterministically. Warns when an entry point is
    shadowed by a built-in or explicitly registered provider of the same name.
    """
    global _ENTRY_POINT_LOADERS
    if _ENTRY_POINT_LOADERS is None:
        loaders: dict[str, ProviderLoader] = {}
        dist_by_name: dict[str, str] = {}
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            dist_name = _entry_point_dist_name(ep)
            if ep.name in loaders:
                raise ValueError(
                    f"Duplicate sandbox provider entry point {ep.name!r} published by "
                    f"{dist_by_name[ep.name]!r} and {dist_name!r}. Rename one of them."
                )
            if ep.name in _BUILTIN_PROVIDER_LOADERS or ep.name in _PROVIDER_REGISTRY:
                LOGGER.warning(
                    f"Sandbox provider entry point {ep.name!r} from {dist_name!r} is shadowed by a "
                    f"built-in or registered provider of the same name and will not be used."
                )
            loaders[ep.name] = ep.load
            dist_by_name[ep.name] = dist_name
        _ENTRY_POINT_LOADERS = loaders
    return _ENTRY_POINT_LOADERS


def plugin_distributions() -> list[str]:
    """Names of the installed distributions that publish providers as entry points."""
    return sorted({ep.dist.name for ep in entry_points(group=ENTRY_POINT_GROUP) if getattr(ep, "dist", None)})


def register_provider(name: str, provider_class: ProviderClass, *, override: bool = False) -> None:
    """Register a sandbox provider class."""
    if not name:
        raise ValueError("Provider name must be non-empty")
    if not override and (name in _PROVIDER_REGISTRY or name in _BUILTIN_PROVIDER_LOADERS):
        raise ValueError(f"Sandbox provider {name!r} is already registered")
    _PROVIDER_REGISTRY[name] = provider_class


def get_provider_class(name: str) -> ProviderClass:
    """Return a provider class by name (explicit > built-in > entry point)."""
    if name in _PROVIDER_REGISTRY:
        return _PROVIDER_REGISTRY[name]
    loader = _BUILTIN_PROVIDER_LOADERS.get(name) or _entry_point_loaders().get(name)
    if loader is not None:
        return loader()
    available = ", ".join(list_providers()) or "<none>"
    raise ValueError(f"Unknown sandbox provider {name!r}. Available providers: {available}")


def create_provider(config: Mapping[str, Any]) -> SandboxProvider:
    """Instantiate a provider from a single-key provider config."""
    if len(config) != 1:
        raise ValueError("Sandbox provider config must contain exactly one provider name")
    provider_name, provider_kwargs = next(iter(config.items()))
    if not isinstance(provider_name, str) or not provider_name:
        raise ValueError("Sandbox provider name must be a non-empty string")
    if provider_kwargs is None:
        provider_kwargs = {}
    if not isinstance(provider_kwargs, Mapping):
        raise TypeError(f"Sandbox provider {provider_name!r} config must be a mapping")

    provider_class = get_provider_class(provider_name)
    return provider_class(**dict(provider_kwargs))


def builtin_provider_name(provider: SandboxProvider) -> str | None:
    """Return the shipped provider's name when its actual implementation matches the registry's built-in class."""
    loader = _BUILTIN_PROVIDER_LOADERS.get(provider.name)
    return provider.name if loader is not None and type(provider) is loader() else None


def provider_service_option_fields(name: str) -> frozenset[str]:
    """The Compose service options (``tmpfs``, ``ulimits``, ``sysctls``, ``security_opt``) provider ``name`` can apply.

    Read from the provider class's ``SERVICE_OPTION_FIELDS`` (see ``SupportsSandboxServiceOptions``), so
    prepare can check a task against the deployment's provider without instantiating it. A provider
    without the attribute applies none of them.
    """
    return frozenset(getattr(get_provider_class(name), "SERVICE_OPTION_FIELDS", frozenset()))


def provider_supports_network(name: str) -> bool:
    """Whether provider ``name`` supports networking between sandboxes (:class:`SupportsSandboxNetwork`), read from
    its class without instantiating it."""
    return issubclass(get_provider_class(name), SupportsSandboxNetwork)


def network_supporting_providers() -> list[str]:
    """Registered provider names that support networking between sandboxes (:class:`SupportsSandboxNetwork`)."""
    return [name for name in list_providers() if provider_supports_network(name)]


def compose_network_error(provider_name: str, *, task_id: str | None = None, source: str | None = None) -> str:
    """Format an actionable error when a Compose task is routed to a provider without sandbox networking."""
    supported = ", ".join(repr(name) for name in network_supporting_providers()) or "'opensandbox'"
    body = (
        f"sandbox provider {provider_name!r} does not support networking between sandboxes for Compose tasks; "
        f"use a provider that supports sandbox networking (available: {supported})"
    )
    prefix = ": ".join(part for part in (task_id, source) if part)
    return f"{prefix}: {body}" if prefix else f"S{body[1:]}"


def list_providers() -> list[str]:
    """List available provider names from all sources."""
    return sorted({*_PROVIDER_REGISTRY, *_BUILTIN_PROVIDER_LOADERS, *_entry_point_loaders()})


def _load_daytona_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.daytona import DaytonaProvider

    return DaytonaProvider


def _load_opensandbox_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.opensandbox import OpenSandboxProvider

    return OpenSandboxProvider


def _load_apptainer_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.apptainer import ApptainerProvider

    return ApptainerProvider


def _load_bwrap_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.bwrap import BwrapProvider

    return BwrapProvider


def _load_enroot_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.enroot import EnrootProvider

    return EnrootProvider


def _load_docker_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.docker import DockerProvider

    return DockerProvider


def _load_ecs_fargate_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.ecs_fargate import EcsFargateProvider

    return EcsFargateProvider


def _load_e2b_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.e2b import E2BProvider

    return E2BProvider


def _load_local_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.local import LocalProvider

    return LocalProvider


def _load_openshell_provider() -> ProviderClass:
    from nemo_gym.sandbox.providers.openshell import OpenShellProvider

    return OpenShellProvider


_BUILTIN_PROVIDER_LOADERS["apptainer"] = _load_apptainer_provider
_BUILTIN_PROVIDER_LOADERS["bwrap"] = _load_bwrap_provider
_BUILTIN_PROVIDER_LOADERS["daytona"] = _load_daytona_provider
_BUILTIN_PROVIDER_LOADERS["docker"] = _load_docker_provider
_BUILTIN_PROVIDER_LOADERS["e2b"] = _load_e2b_provider
_BUILTIN_PROVIDER_LOADERS["ecs_fargate"] = _load_ecs_fargate_provider
_BUILTIN_PROVIDER_LOADERS["enroot"] = _load_enroot_provider
_BUILTIN_PROVIDER_LOADERS["local"] = _load_local_provider
_BUILTIN_PROVIDER_LOADERS["opensandbox"] = _load_opensandbox_provider
_BUILTIN_PROVIDER_LOADERS["openshell"] = _load_openshell_provider
