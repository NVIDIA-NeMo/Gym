# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Egress rules that limit a sandbox to a few hosts, for agents and for resources servers that lend a sandbox."""

import ipaddress
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml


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


def load_egress_allow_list(path: str | Path) -> dict[str, Any]:
    """Read a per-task egress allow-list file (``benchmarks/egress_allow_lists/``).

    The file has ``all_tasks`` (hosts every task reaches), ``tasks`` (task name to hosts) and optionally ``grading``,
    the same two keys for what a separate verifier reaches.
    """
    allow_list = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(allow_list, dict) or allow_list.get("version") != 1:
        raise ValueError(f"{path} is not a version 1 egress allow-list")
    return allow_list


def task_egress_policy(
    allow_list: dict[str, Any] | None,
    task_name: str,
    *,
    grading: bool = False,
    extra_hosts: Iterable[str] = (),
    server_urls: Iterable[str] = (),
) -> dict[str, object]:
    """The egress policy that limits ``task_name`` to its allow-list hosts, ``extra_hosts`` and ``server_urls``.

    ``.example.com`` opens ``example.com`` and its subdomains; other hosts, and ``extra_hosts``, are exact. Tasks are
    keyed by the last segment of their name. ``grading`` selects the ``grading`` section when the file has one.
    ``server_urls`` are servers the sandbox calls, such as the model server: each one's host is allowed, and a host
    the sandbox cannot reach (loopback) raises ``ValueError``. Without an ``allow_list`` only ``extra_hosts`` and
    ``server_urls`` are reachable.
    """
    allow_list = allow_list or {}
    section = allow_list["grading"] if grading and "grading" in allow_list else allow_list
    hosts = [*section.get("all_tasks", ()), *section.get("tasks", {}).get(task_name.rsplit("/", 1)[-1], ())]
    targets = [t for host in hosts for t in ((host[1:], "*" + host) if host.startswith(".") else (host,))]
    return allowlist_policy([*targets, *extra_hosts, *(reachable_host(url) for url in server_urls)])
