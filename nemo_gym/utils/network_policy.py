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
"""Egress rules that limit a sandbox to a few hosts, for agents and for resources servers that lend a sandbox."""

import ipaddress
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

from nemo_gym.config.global_config import MODEL_SERVER_TYPE_KEY_NAME, maybe_get_global_config_dict


def reachable_host(url: str) -> str:
    """Return the host of ``url``, or raise ``ValueError`` if a remote sandbox cannot reach it (loopback or none)."""
    target = urlsplit(url).hostname
    try:
        address = ipaddress.ip_address(target) if target else None
    except ValueError:
        address = None
    if (
        not target
        or target.lower().rstrip(".") == "localhost"
        or (address and (address.is_loopback or address.is_unspecified))
    ):
        raise ValueError(
            "Model/tool endpoint must advertise a sandbox-reachable host. Set use_absolute_ip=true "
            "or bind the server to an explicitly reachable host; rewriting a loopback URL is insufficient."
        )
    return target


def restricted_network_policy(provider_name: str, urls: list[str]) -> dict[str, object]:
    """Fail closed when a provider or endpoint cannot support network isolation."""
    if provider_name != "opensandbox":
        raise ValueError("Restricted network access requires the OpenSandbox network-policy provider")
    return allowlist_policy([reachable_host(url) for url in urls])


def allowlist_policy(hosts: Iterable[str]) -> dict[str, object]:
    """The OpenSandbox egress policy that denies everything but ``hosts``; no hosts denies all egress."""
    # The egress sidecar strips a query name's trailing dot, so a rule written with one would never match.
    targets = sorted({host.rstrip(".") for host in hosts})
    return {"defaultAction": "deny", "egress": [{"action": "allow", "target": target} for target in targets]}


def model_server_hosts() -> list[str]:
    """Hosts of the model servers in this process's Gym config that a remote sandbox can reach, sorted.

    A provider adds them to its deny-by-default egress policy, so a harness inside a sandbox still reaches the model.
    A model server on a loopback host is left out, and so is every server when the process has no Gym config.
    """
    hosts = set()
    for server in (maybe_get_global_config_dict() or {}).values():
        implementations = server.get(MODEL_SERVER_TYPE_KEY_NAME) if isinstance(server, Mapping) else None
        for implementation in (implementations or {}).values() if isinstance(implementations, Mapping) else ():
            host = implementation.get("host") if isinstance(implementation, Mapping) else None
            if not isinstance(host, str):
                continue
            try:
                hosts.add(reachable_host(f"http://{host}"))
            except ValueError:
                continue
    return sorted(hosts)


# The egress rules a provider can apply by default, to a sandbox that names no policy of its own. ``model_and_tools``
# is left out: a provider knows the run's model servers, not which servers a harness calls for tools.
DEFAULT_NETWORK_RULES = ("inherit", "no_network", "model_only", "hosts_only")


def check_default_network(section: str, rule: object, allowed_hosts: object) -> tuple[str, ...]:
    """Validate a provider config's ``network_rule`` and ``allowed_hosts``; return the hosts as a tuple."""
    if rule not in DEFAULT_NETWORK_RULES:
        raise ValueError(f"{section}.network_rule must be one of {', '.join(DEFAULT_NETWORK_RULES)}, got {rule!r}")
    if isinstance(allowed_hosts, str) or not isinstance(allowed_hosts, Sequence):
        raise ValueError(f"{section}.allowed_hosts must be a list of host names or addresses")
    if not all(isinstance(host, str) and host for host in allowed_hosts):
        raise ValueError(f"{section}.allowed_hosts entries must be non-empty strings")
    return tuple(allowed_hosts)


def default_network_hosts(rule: str, allowed_hosts: Iterable[str]) -> list[str]:
    """The hosts a provider's default ``rule`` allows: for ``model_only`` the run's model servers, then
    ``allowed_hosts``."""
    return [*(model_server_hosts() if rule == "model_only" else ()), *allowed_hosts]


# Providers whose default ``create.network_rule`` denies egress, and that take an explicit ``network_policy``.
_DEFAULT_DENY_PROVIDERS = frozenset({"opensandbox", "e2b"})


def public_network_options(provider_config: Mapping[str, Any], provider_options: Mapping[str, Any]) -> dict[str, Any]:
    """``provider_options`` for a sandbox whose task declares public internet access.

    Where the provider ``provider_config`` names (a resolved block, ``{name: settings}``) would apply its default
    rule, ``model_only``, an allow-by-default ``network_policy`` is added, so the task keeps the internet it declares.

    The options are unchanged when they already carry a policy (one that is ``None`` is unset, as the providers read
    it; an empty one is a policy), when the provider has no such default, and whenever
    the provider block makes its own choice of egress, which a task does not override: a ``create.network_rule``
    other than ``model_only`` (``inherit`` already leaves egress open and may accept no policy at all; ``no_network``
    and ``hosts_only`` are the operator's restriction), a ``create.allow_internet_access`` that is set, either way,
    or a ``create.network`` of its own.
    """
    options = dict(provider_options)
    (name,) = provider_config
    settings = provider_config[name]
    create = (settings.get("create") if isinstance(settings, Mapping) else None) or {}
    if (
        name not in _DEFAULT_DENY_PROVIDERS
        or options.get("network_policy") is not None
        or create.get("network_rule", "model_only") != "model_only"
        or create.get("allow_internet_access") is not None
        or create.get("network")
    ):
        return options
    return {**options, "network_policy": {"defaultAction": "allow", "egress": []}}
