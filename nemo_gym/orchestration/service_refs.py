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
"""`service:` references in a benchmark's `run` config.

`service:NAME` as the value of a server type replaces the whole server; `service:NAME.field` fills one
value. Each service describes its own fields through an `accessors(name)` method; this module only walks
the config and substitutes them.
"""

import re
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


SERVICE_REF_PREFIX = "service:"
# Server type -> the (url, model, api_key) field names that `service:NAME` fills in.
SERVER_TYPE_FIELDS = {
    "vllm_model": ("base_url", "model", "api_key"),
    "openai_model": ("openai_base_url", "openai_model", "openai_api_key"),
}
# (server type, URL field) -> whether the field takes a list of URLs. A pair not listed here is unknown: submit
# does not read the model servers' configs, so it cannot tell.
URL_FIELD_TAKES_LIST = {
    ("vllm_model", "base_url"): True,
    ("openai_model", "openai_base_url"): False,
}
SERVICE_FIELDS = ("url", "host", "port", "model", "api_key")
# Placeholder for clients that require a key; neither vLLM nor a declarative service supplies one.
PLACEHOLDER_KEY = "dummy"  # pragma: allowlist secret


def service_host_env_var(service_name: str) -> str:
    """Driver env var holding a pinned service's hostname, known only once the job has nodes."""
    return f"GYM_SERVICE_{re.sub(r'[^A-Z0-9]', '_', service_name.upper())}_HOST"


def service_port_env_var(service_name: str) -> str:
    """Env var holding the port a component answers on, exported beside its host."""
    return f"GYM_SERVICE_{re.sub(r'[^A-Z0-9]', '_', service_name.upper())}_PORT"


@dataclass(frozen=True)
class ServiceAccessors:
    """A service's named fields as strings. A pinned service's host is only known once the job has nodes,
    so it is an OmegaConf reference to a driver env var and `host_deferred` is set."""

    url: str | list[str]
    # None for a service with no front: no single value exists, and `url` lists one address per copy.
    host: str | None
    port: str | None
    model: str
    api_key: str = PLACEHOLDER_KEY
    # The component paths whose hosts these values read from driver env vars.
    host_paths: tuple[str, ...] = ()


def resolve_service_refs(
    run: dict[str, Any], services: Mapping[str, Any], plan: Callable[[], Any] | None = None
) -> tuple[dict[str, Any], set[str]]:
    """`run` with its `service:` references resolved, and the services whose deferred host it used.

    The result is a new dict: the input may be shared with the caller, who may keep it as a record of
    what was submitted. `services` maps names to configs; those that serve a model have `accessors(name, plan)`.
    `plan` returns the job's plan when a service needs where its components run.
    """
    deferred: set[str] = set()
    return _resolve(run, services, deferred, None, plan), deferred


def check_host_var_collisions(deferred: set[str]) -> None:
    """Reject two services that would be exported to the driver under the same variable."""
    by_var: dict[str, str] = {}
    for name in sorted(deferred):
        var = service_host_env_var(name)
        if var in by_var:
            raise ValueError(
                f"'{SERVICE_REF_PREFIX}{by_var[var]}' and '{SERVICE_REF_PREFIX}{name}' are both pinned services "
                f"whose hosts would be exported as {var}. Rename one so the names differ in more than punctuation."
            )
        by_var[var] = name


def _resolve(
    run: dict[str, Any],
    services: Mapping[str, Any],
    deferred: set[str],
    parent: str | None,
    plan: Callable[[], Any] | None,
) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for key, value in run.items():
        if isinstance(value, dict):
            resolved[key] = _resolve(value, services, deferred, key, plan)
        elif isinstance(value, str) and value.startswith(SERVICE_REF_PREFIX):
            name, _, field = value[len(SERVICE_REF_PREFIX) :].partition(".")
            accessors = _accessors(name, services, plan)
            deferred.update(accessors.host_paths)
            if field:
                if field not in SERVICE_FIELDS:
                    raise ValueError(f"'{value}': unknown field '{field}' (one of {', '.join(SERVICE_FIELDS)}).")
                if field == "url" and parent is not None:
                    _check_url_count(value, parent, key, accessors.url)
                if getattr(accessors, field) is None:
                    raise ValueError(
                        f"'{value}': '{name}' has no front, so it has no single {field}: it exposes "
                        f"{len(accessors.url)} URLs. Reference `{SERVICE_REF_PREFIX}{name}.url`, or give the service "
                        "a front."
                    )
                resolved[key] = getattr(accessors, field)
            elif key in SERVER_TYPE_FIELDS:
                url_field, model_field, key_field = SERVER_TYPE_FIELDS[key]
                _check_url_count(value, key, url_field, accessors.url)
                resolved[key] = {url_field: accessors.url, model_field: accessors.model, key_field: accessors.api_key}
            else:
                raise ValueError(
                    f"'{value}' is under '{key}', which is not a server type "
                    f"({', '.join(SERVER_TYPE_FIELDS)}); name a field instead, like '{value}.url'."
                )
        else:
            resolved[key] = value
    return resolved


def _check_url_count(reference: str, server_type: str, url_field: str, url: str | list[str]) -> None:
    """One address fits any field. Several (a service with copies and no front) need a field that takes a list: a pair known
    not to is an error, and an unknown pair passes through with a warning, since a mismatch then fails when Gym starts."""
    if isinstance(url, str) or len(url) < 2:
        return
    takes_list = URL_FIELD_TAKES_LIST.get((server_type, url_field))
    if takes_list is False:
        raise ValueError(
            f"'{reference}' has {len(url)} URLs, and {server_type}.{url_field} takes one. "
            "Use a server type whose URL field takes a list, or bind a service that has a single address."
        )
    if takes_list is None:
        warnings.warn(
            f"'{reference}' binds {len(url)} URLs to {server_type}.{url_field}, a field submit cannot verify takes a "
            "list. If it takes one URL, the run fails when Gym starts.",
            stacklevel=2,
        )


def _accessors(name: str, services: Mapping[str, Any], plan: Callable[[], Any] | None) -> ServiceAccessors:
    if name not in services:
        raise ValueError(f"'{SERVICE_REF_PREFIX}{name}' does not match any service ({', '.join(sorted(services))}).")
    service = services[name]
    if not hasattr(service, "accessors"):
        raise ValueError(f"'{SERVICE_REF_PREFIX}{name}' is a {service.type} service, which does not serve a model.")
    return service.accessors(name, plan)
