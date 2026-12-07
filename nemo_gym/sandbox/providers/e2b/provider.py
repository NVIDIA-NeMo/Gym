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

"""Sandbox provider backed by the E2B Python SDK.

Works against e2b.dev itself and against any e2b-compatible gateway (point
``connection.api_url``/``connection.sandbox_url`` at it).

Two E2B concepts differ from the provider-neutral :class:`SandboxSpec` and are
handled explicitly rather than silently:

**Templates, not images.** E2B starts sandboxes from a pre-built *template*
name or ID, not from an arbitrary registry reference. Because tagged template
names and OCI image references can both contain ``:``, the direct
``SandboxSpec.image`` shortcut is deliberately limited to unambiguous names in
``[A-Za-z0-9_-]``. Use ``provider_options.template`` or
``create.template_map`` for tagged names, IDs, and image references.

**Resources are fixed at template build time.** ``cpu_count``/``memory_mb`` are
arguments to the template *build*, so a per-sandbox
``SandboxSpec.resources`` cannot be honoured at create time. Requests are
reported once per provider instance (or raise, with ``create.strict_resources``)
instead of being dropped quietly.

**Snapshots keep processes.** A snapshot (``create_snapshot``) saves the whole
VM: memory, running processes and disk. A sandbox created from it resumes those
processes where they were, so the provider declares ``capabilities.snapshot_keeps`` with ``"processes"``.
The snapshot is usable as soon as the call returns.

**Commands run in login shells.** The SDK starts every command as
``bash -l -c`` and every terminal as ``bash -i -l``. A process does start with
its image's environment, but a Debian image's ``/etc/profile`` then resets
``PATH``. Each new sandbox therefore gets a ``profile.d`` hook
(``create.restore_login_env``) that gives a login shell back the environment it
started with.

**Idle sandboxes.** An agent's sandbox sits idle while the agent waits on its
model. With ``create.idle_policy`` the provider parks a sandbox that no request
has touched for ``create.idle_timeout_s`` and brings it back before the next
request, so an idle sandbox holds no CPU or memory on the backend. ``pause``
keeps the sandbox on its node. ``suspend`` snapshots it to the backend's durable
storage and kills it; the next request creates a sandbox from the snapshot
wherever the backend places it.
"""

import asyncio
import contextlib
import ipaddress
import json
import logging
import math
import os
import re
import shlex
import uuid
from collections.abc import AsyncIterator, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from time import monotonic
from typing import Any, Awaitable, Callable, ClassVar, TypeVar

from nemo_gym.sandbox.attribution import AttributionConfig
from nemo_gym.sandbox.providers.base import (
    NETWORK_RULES,
    NetworkRule,
    SandboxCapabilities,
    SandboxCreateError,
    SandboxEndpoint,
    SandboxExecResult,
    SandboxHandle,
    SandboxProviderOptionTypeError,
    SandboxSnapshotError,
    SandboxSnapshotInfo,
    SandboxSnapshotNotFoundError,
    SandboxSpec,
    SandboxStatus,
)
from nemo_gym.sandbox.providers.e2b._sdk import E2B_SDK_CONSTRAINT, require_e2b_sdk
from nemo_gym.sandbox.providers.utils import require_shell_text
from nemo_gym.utils.network_policy import allowlist_policy, check_default_network, default_network_hosts


LOGGER = logging.getLogger(__name__)

T = TypeVar("T")

# Non-process exec sentinel, shared with the other providers.
SANDBOX_RUNTIME_RETURN_CODE = 125

# Conservative direct-template shortcut. E2B also supports tagged names such
# as ``name:v1`` and template IDs, but those must be explicit because ``:`` and
# other punctuation overlap with OCI image syntax in ``SandboxSpec.image``.
_DIRECT_TEMPLATE_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# How a deployment publishes sandbox ports. See ``E2BProvider.endpoint``.
_PORT_ROUTING_MODES = ("auto", "hostname", "gateway")

# What happens to an idle sandbox. See ``E2BCreateConfig.idle_policy``.
_IDLE_POLICIES = ("never", "pause", "suspend")
# How long an explicit pause() waits for in-flight requests before giving up.
_PAUSE_DRAIN_TIMEOUT_S = 120.0

# Passed straight through to the SDK (``ApiParams``) on every call.
_API_PARAM_KEYS = (
    "api_key",
    "api_url",
    "sandbox_url",
    "domain",
    "debug",
    "validate_api_key",
    "headers",
    "api_headers",
    "proxy",
)

# ``create.network`` keys -> REST API field names.
_NETWORK_API_KEYS = {"allow_out": "allowOut", "deny_out": "denyOut"}


# Provider options a spec may carry. ``resource_requests`` is OpenSandbox's and is reported, not applied: E2B fixes
# resources when the template is built. ``network_policy`` maps onto E2B's ``network`` create option.
_PROVIDER_OPTION_KEYS = frozenset({"template", "resource_requests", "network_policy"})
_NETWORK_POLICY_KEYS = frozenset({"defaultAction", "egress"})

# Every command carries this marker in its environment, so the processes a timed-out command left behind can be
# found and killed. Never by process group: envd runs commands in its own group, and killing it ends the sandbox.
_EXEC_MARKER_ENV = "NEMO_GYM_E2B_EXEC"
_KILL_MARKED_SCRIPT = (
    'm={marker}; for d in /proc/[0-9]*; do p=${{d#/proc/}}; [ "$p" = "$$" ] && continue; '
    'while IFS= read -r -d "" e; do [ "$e" = "$m" ] && {{ kill -KILL "$p" 2>/dev/null; break; }}; '
    'done 2>/dev/null < "$d/environ"; done; true'
)
_KILL_MARKED_TIMEOUT_S = 30.0

# A sandbox process starts with its image's environment, but the SDK runs every command and terminal in a login shell,
# and a Debian image's /etc/profile resets PATH: the directories the image added (/usr/local/go/bin,
# /usr/local/cargo/bin, /opt/conda/bin, ...) are lost, and a test command fails with "go: command not found". Sourced
# last by every login shell, this hook puts back the environment the shell started with: its variables as they were,
# and PATH with the starting entries first, then any the profile added. dash also reads profile.d, so a shell that is
# not bash returns at the first line, before the bash-only syntax. bash's own read-only variables are left alone:
# setting one ends the shell, whatever follows the export. An inherited SHELLOPTS can turn errexit on, so an export
# that fails for another reason, such as a name that is no identifier, is passed over explicitly.
_LOGIN_ENV_HOOK_PATH = "/etc/profile.d/zz-nemo-gym-env.sh"
_LOGIN_ENV_HOOK = r"""# Written by NeMo Gym's E2B provider: give this login shell back the environment it started with.
[ -n "${BASH_VERSION-}" ] && [ -r "/proc/$$/environ" ] || return 0
__ng_path=
while IFS= read -r -d '' __ng_var; do
  case $__ng_var in
    PATH=*) __ng_path=${__ng_var#PATH=} ;;
    PWD=*|OLDPWD=*|SHLVL=*|_=*) ;;
    SHELLOPTS=*|BASHOPTS=*|BASH_VERSINFO=*|EUID=*|PPID=*|UID=*) ;;
    *=*) export "$__ng_var" 2>/dev/null || : ;;
  esac
done <"/proc/$$/environ"
__ng_merged=
while IFS= read -r -d: __ng_dir; do
  case ":$__ng_merged:" in
    *":$__ng_dir:"*) ;;
    *) [ -n "$__ng_dir" ] && __ng_merged=${__ng_merged:+$__ng_merged:}$__ng_dir ;;
  esac
done <<<"$__ng_path:$PATH:"
export PATH=$__ng_merged
unset __ng_path __ng_var __ng_merged __ng_dir
"""

# A command that raised a timeout this close to its deadline ran out its deadline (E2B ends the stream at, or a hair
# before, the configured timeout); an earlier timeout is a transport failure.
_DEADLINE_FRACTION = 0.99
_TIMEOUT_RETURN_CODE = 124

# A kill that finds no sandbox is checked again after this delay: a gateway replica that has not seen the sandbox can
# answer "not found" for one that still runs.
KILL_RECHECK_DELAY_S = 1.0

# A kill of a sandbox in its new-sandbox grace period (``operations.new_sandbox_grace_s``) that finds nothing is
# repeated after this delay until the sandbox is found or the grace period ends. So is the write of the login-shell
# hook into a new sandbox.
NEW_SANDBOX_RETRY_S = 1.0

# AgentENV answers a lease renewal of a sandbox it is killing with 500 "sandbox ... is in invalid state Killing".
_DYING_STATE = re.compile(r"invalid state Kill(?:ing|ed)\b")

# The resource warning is logged once per process; later templates are logged at DEBUG.
_resource_warning_logged = False

# Lease renewal: at most this many renewals at once, each cut off after this long, lookups included.
LEASE_RENEW_CONCURRENCY = 64
LEASE_RENEW_TIMEOUT_S = 10.0
# A lease is dropped only after this many renewal rounds in a row found no sandbox.
LEASE_NOT_FOUND_ROUNDS = 2
# How long ``aclose`` waits for cleanup that runs off a cancel's path: the kills of sandboxes whose create was
# cancelled, and the deletes of snapshots whose request returned no id.
CLEANUP_DRAIN_TIMEOUT_S = 30.0

# Waiting for a new sandbox to become reachable (``create.reachable_timeout_s``): each no-op probe is cut off after
# REACHABLE_PROBE_TIMEOUT_S, and a 502 is retried after a delay that doubles up to REACHABLE_RETRY_MAX_DELAY_S.
REACHABLE_PROBE_TIMEOUT_S = 30.0
REACHABLE_RETRY_DELAY_S = 1.0
REACHABLE_RETRY_MAX_DELAY_S = 8.0


class E2BCreateError(SandboxCreateError):
    """Raised when a sandbox cannot be created."""


class E2BResumeError(RuntimeError):
    """Raised when a parked sandbox cannot be brought back for a request."""


class E2BSandboxUnreachableError(RuntimeError):
    """Raised when the E2B gateway could not reach a sandbox it reports as running (HTTP 502, or the SDK's
    ``SandboxUnreachableException``); the sandbox may still be alive."""


class E2BSnapshotError(SandboxSnapshotError):
    """Raised when the installed e2b SDK or the service cannot snapshot a sandbox."""


def _is_not_found(error: BaseException | None, e2b: Any) -> bool:
    """Whether an SDK error says the resource does not exist, including a 404 the SDK could not parse."""
    if error is None:
        return False
    not_found = tuple(
        exc
        for exc in (getattr(e2b, "NotFoundException", None), getattr(e2b, "SandboxNotFoundException", None))
        if isinstance(exc, type)
    )
    if not_found and isinstance(error, not_found):
        return True
    return getattr(error, "status_code", None) == 404 or str(error).startswith("404:")


def _is_missing_template(error: BaseException | None) -> bool:
    """Whether a create failed because its template does not exist: AgentENV answers HTTP 400 "template ... not found"
    for a template or snapshot id it does not have."""
    if error is None:
        return False
    message = str(error)
    bad_request = getattr(error, "status_code", None) == 400 or message.startswith("400:")
    return bad_request and "not found" in message.lower()


def _is_refused(error: BaseException) -> bool:
    """Whether the service answered a request with a client error other than a timeout, so it did not carry it out.

    Read from the status the SDK puts on its error, or failing that from the ``"<status>:"`` its message starts with.
    An error with no status (a dropped connection, a reply the SDK cannot parse) does not count: the request may
    have been carried out.
    """
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        prefix = str(error)[:4]
        status = int(prefix[:3]) if prefix[:3].isdigit() and prefix.endswith(":") else None
    return status is not None and 400 <= status < 500 and status != 408


def _is_unreachable(error: BaseException, e2b: Any) -> bool:
    """Whether the gateway could not reach a sandbox (HTTP 502); the sandbox may still be alive."""
    unreachable = getattr(e2b, "SandboxUnreachableException", None)
    if isinstance(unreachable, type):
        if isinstance(error, unreachable):
            return True
    elif _is_sandbox_timeout(error, e2b):
        return True
    return getattr(error, "status_code", None) == 502 or str(error).startswith("502:")


def _is_sandbox_timeout(error: BaseException, e2b: Any) -> bool:
    """Whether ``error`` is how an SDK without ``SandboxUnreachableException`` reports a 502 from the gateway.

    Such an SDK raises a ``TimeoutException`` built by its ``format_sandbox_timeout_exception``, for a 502 from the
    sandbox's HTTP API and for an unavailable command stream, and for nothing else. The error carries no status, so
    it is told from the SDK's other timeouts by the text that formatter appends, read from the SDK itself. A sandbox
    that reached its lifetime gets the same error, so callers bound their retries.
    """
    timeout = getattr(e2b, "TimeoutException", None)
    formatter = getattr(getattr(e2b, "exceptions", None), "format_sandbox_timeout_exception", None)
    if not isinstance(timeout, type) or not isinstance(error, timeout) or not callable(formatter):
        return False
    return str(error).endswith(str(formatter("")))


def _network_options(network_policy: Any) -> dict[str, list[str]]:
    """Map an OpenSandbox-shaped ``network_policy`` onto E2B's ``network`` create option.

    ``{"defaultAction": "deny", "egress": [{"action": "allow", "target": T}, ...]}`` denies all egress but the allowed
    targets; ``defaultAction: allow`` denies only the targets marked ``deny``. Anything else is refused rather than
    applied loosely.
    """
    if not isinstance(network_policy, Mapping) or not set(network_policy) <= _NETWORK_POLICY_KEYS:
        raise ValueError(
            "E2B provider option 'network_policy' must be a mapping with only defaultAction and egress, "
            f"got {network_policy!r}"
        )
    default = network_policy.get("defaultAction", "allow")
    if default not in ("allow", "deny"):
        raise ValueError(f"network_policy.defaultAction must be 'allow' or 'deny', got {default!r}")
    targets: dict[str, list[str]] = {"allow": [], "deny": []}
    for rule in network_policy.get("egress") or []:
        if (
            not isinstance(rule, Mapping)
            or rule.get("action") not in targets
            or not isinstance(rule.get("target"), str)
        ):
            raise ValueError(f"network_policy.egress rules need action allow|deny and a target string, got {rule!r}")
        if rule["action"] == "deny":
            # E2B's deny list takes addresses only; a host name there would be refused, or not enforced.
            try:
                ipaddress.ip_network(rule["target"], strict=False)
            except ValueError:
                raise ValueError(
                    f"network_policy can deny only an IP address or CIDR block on E2B, not {rule['target']!r}: use "
                    "defaultAction deny with allow rules"
                ) from None
        targets[rule["action"]].append(rule["target"])
    if default == "deny":
        if targets["deny"]:
            # Allow entries override the blanket deny, so a deny rule inside an allowed range would be dropped.
            raise ValueError("network_policy deny rules under defaultAction deny cannot be represented on E2B")
        return {"deny_out": ["0.0.0.0/0"], "allow_out": targets["allow"]}
    return {"deny_out": targets["deny"]} if targets["deny"] else {}


def _require_e2b_sdk() -> Any:
    """Load the optional SDK through the shared helper.

    Keep this small wrapper local so provider unit tests can replace the SDK
    without importing or contacting E2B.
    """
    return require_e2b_sdk("The e2b sandbox provider")


def _config_from_mapping(cls: type[T], value: Any) -> T:
    """Build a config dataclass from a mapping, rejecting unknown keys."""
    if value is None:
        return cls()
    if isinstance(value, cls):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(f"{cls.__name__} expects a mapping, got {type(value).__name__}")
    allowed = {f.name for f in fields(cls)}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(
            f"Unknown {cls.__name__} keys: {', '.join(sorted(unknown))}. Expected: {', '.join(sorted(allowed))}"
        )
    return cls(**dict(value))


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and (
        isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))
    )


def _validate_optional_number(name: str, value: Any, *, positive: bool) -> None:
    operator = "> 0" if positive else ">= 0"
    if value is not None and (not _is_finite_number(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f"{name} must be {operator}")


def _validate_nonnegative_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be >= 0")


def _validate_nonnegative_number(name: str, value: Any) -> None:
    if not _is_finite_number(value) or value < 0:
        raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class E2BConnectionConfig:
    """Connection settings forwarded to the SDK.

    Any field left ``None`` falls back to the SDK's own environment variables
    (``E2B_API_KEY``, ``E2B_API_URL``, ``E2B_SANDBOX_URL``, ``E2B_DOMAIN``, ...).
    """

    api_key: str | None = None
    api_url: str | None = None
    sandbox_url: str | None = None
    domain: str | None = None
    debug: bool | None = None
    validate_api_key: bool | None = None
    headers: dict[str, str] | None = None
    api_headers: dict[str, str] | None = None
    proxy: str | None = None
    request_timeout_s: float | None = None
    # How ``endpoint()`` publishes a sandbox port. "auto" resolves to "gateway"
    # when a sandbox URL is configured and "hostname" otherwise, mirroring the
    # SDK's own rule for whether one origin fronts every sandbox.
    port_routing: str = "auto"
    # Scheme for "hostname" routing. None mirrors the SDK (http in debug mode,
    # https otherwise); set it for a deployment that serves wildcard DNS over
    # plain HTTP. Ignored by "gateway" routing, which takes the scheme from the
    # gateway URL itself.
    port_scheme: str | None = None

    def __post_init__(self) -> None:
        _validate_optional_number("connection.request_timeout_s", self.request_timeout_s, positive=False)
        if self.port_routing not in _PORT_ROUTING_MODES:
            raise ValueError(f"connection.port_routing must be one of {', '.join(_PORT_ROUTING_MODES)}")
        if self.port_scheme is not None and self.port_scheme not in {"http", "https"}:
            raise ValueError("connection.port_scheme must be 'http' or 'https'")


@dataclass(frozen=True)
class E2BCreateConfig:
    """Sandbox creation settings."""

    # Template name or ID used only when SandboxSpec.image is omitted.
    template: str | None = None
    # Explicit ``SandboxSpec.image`` -> template name or ID mapping. Needed whenever
    # image references are not themselves valid aliases (registry refs contain
    # '/' and ':', which E2B rejects).
    template_map: dict[str, str] = field(default_factory=dict)
    # Sandbox timeout in seconds; the lifecycle policy selects pause or kill.
    # ``SandboxSpec.ttl_s`` overrides it per sandbox.
    timeout_s: float | None = 3600.0
    # True pauses/resumes; False kills at timeout; None sends no lifecycle. E2B 2.42+ then leaves
    # the choice to the server, and AgentENV pauses without resume and never evicts the sandbox.
    auto_resume: bool | None = field(default=False, kw_only=True)
    # A lease in seconds, named as on OpenSandbox. The sandbox is created with this timeout and the provider that
    # created it renews it every third of a lease, up to the sandbox's own lifetime; a process that dies stops
    # renewing, so its sandboxes end one lease later instead of at their full lifetime. None creates with the full
    # lifetime and does not renew. Needs ``timeout_s``: a lease without a lifetime would be renewed for ever.
    renew_ttl_s: float | None = field(default=None, kw_only=True)
    # Seconds to wait, after a create, until the gateway reaches the new sandbox. AgentENV can report a sandbox as
    # created while its gateway still answers 502 "could not be reached"; the provider then runs a no-op command until
    # it succeeds, so callers never get a sandbox whose first command fails. None hands the sandbox over at once.
    reachable_timeout_s: float | None = field(default=None, kw_only=True)
    # Install the login-shell hook (``_LOGIN_ENV_HOOK``) in every new sandbox, so commands keep the PATH their image
    # declares. A sandbox whose hook cannot be written is killed and the create fails. False, the default, leaves
    # login shells as the template has them.
    restore_login_env: bool = field(default=False, kw_only=True)
    # E2B's own switch for outbound access. Unset, the default, leaves egress to ``network_rule``. Set, it takes
    # priority over the rule: ``true`` is unrestricted egress and ``false`` denies all of it.
    allow_internet_access: bool | None = None
    # The egress rule (see ``NetworkRule``) of a sandbox whose provider_options names no network_policy.
    # ``model_only``, the default, denies all egress but the hosts of the run's model servers and
    # ``allowed_hosts``; ``no_network`` and ``hosts_only`` allow only ``allowed_hosts``; ``inherit`` is
    # unrestricted egress. A ``network`` of your own (below) is used as written in place of the rule.
    network_rule: NetworkRule = field(default="model_only", kw_only=True)
    allowed_hosts: tuple[str, ...] = field(default=(), kw_only=True)
    secure: bool = True
    # Outbound traffic rules, passed as the SDK's ``network`` option:
    # ``allow_out``/``deny_out`` lists of CIDRs, IPs or hostnames. ``deny_out:
    # [0.0.0.0/0]`` with an ``allow_out`` list permits only the listed hosts.
    network: dict[str, list[str]] | None = None
    # Deployment-specific create parameters, sent as the API's
    # ``customExtensionParams`` (AgentEnv). The SDK cannot send this field, so
    # setting it creates sandboxes through ``POST /sandboxes`` directly.
    custom_extension_params: dict[str, Any] | None = None
    # Raise instead of warning when a spec requests resources E2B cannot apply
    # per sandbox (they are fixed when the template is built).
    strict_resources: bool = False
    # What happens to a sandbox that no request has touched for
    # ``idle_timeout_s`` since its create or its last request. ``pause`` pauses
    # it and resumes it before the next request: it holds no CPU or memory while
    # its agent waits on a model, each idle period costs one pause and one
    # resume, and it resumes on the node that paused it. ``suspend`` instead
    # snapshots the sandbox to the backend's durable storage and kills it; the
    # next request creates a sandbox from the snapshot (``create_from_snapshot``),
    # on whichever node the backend picks, and deletes the snapshot. The Gym
    # handle keeps its ID while the sandbox behind it changes on every restore.
    # ``never`` leaves sandboxes running until they are closed.
    idle_policy: str = field(default="never", kw_only=True)
    idle_timeout_s: float = field(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        if self.template is not None and (not isinstance(self.template, str) or not self.template.strip()):
            raise ValueError("create.template must be a non-empty string when provided")
        if not isinstance(self.template_map, Mapping):
            raise TypeError("create.template_map must be a mapping")
        for image, template in self.template_map.items():
            if not isinstance(image, str) or not image.strip():
                raise ValueError("create.template_map keys must be non-empty strings")
            if not isinstance(template, str) or not template.strip():
                raise ValueError("create.template_map values must be non-empty template strings")
        _validate_optional_number("create.timeout_s", self.timeout_s, positive=True)
        if self.network is not None:
            if not isinstance(self.network, Mapping):
                raise TypeError("create.network must be a mapping")
            unknown = set(self.network) - set(_NETWORK_API_KEYS)
            if unknown:
                raise ValueError(
                    f"Unknown create.network keys: {', '.join(sorted(unknown))}. Expected: allow_out, deny_out"
                )
            for key, rules in self.network.items():
                if not isinstance(rules, (list, tuple)) or not all(isinstance(rule, str) for rule in rules):
                    raise ValueError(f"create.network.{key} must be a list of strings")
        if self.custom_extension_params is not None and not isinstance(self.custom_extension_params, Mapping):
            raise TypeError("create.custom_extension_params must be a mapping")
        if self.auto_resume is not None and not isinstance(self.auto_resume, bool):
            raise ValueError("create.auto_resume must be a boolean or None")
        _validate_optional_number("create.renew_ttl_s", self.renew_ttl_s, positive=True)
        if self.renew_ttl_s is not None and self.timeout_s is None:
            raise ValueError("create.renew_ttl_s needs create.timeout_s: a lease without a lifetime never ends")
        _validate_optional_number("create.reachable_timeout_s", self.reachable_timeout_s, positive=True)
        if not isinstance(self.restore_login_env, bool):
            raise ValueError("create.restore_login_env must be a boolean")
        if self.allow_internet_access is not None and not isinstance(self.allow_internet_access, bool):
            raise ValueError("create.allow_internet_access must be a boolean or None")
        if self.idle_policy not in _IDLE_POLICIES:
            raise ValueError(f"create.idle_policy must be one of {', '.join(_IDLE_POLICIES)}")
        _validate_nonnegative_number("create.idle_timeout_s", self.idle_timeout_s)
        object.__setattr__(
            self, "allowed_hosts", check_default_network("create", self.network_rule, self.allowed_hosts)
        )


@dataclass(frozen=True)
class E2BExecConfig:
    """Command execution settings."""

    # Applied when the provider receives ``timeout_s=None``. The public NeMo Gym
    # sandbox facade passes its own 180-second default unless callers override it.
    default_timeout_s: float | None = 180.0
    user: str | None = None
    request_timeout_s: float | None = None
    # Start commands detached and reattach by pid if the output stream drops.
    # The command keeps running inside the sandbox when the stream dies, so its
    # exit code survives a control-plane restart that would otherwise fail the
    # command outright.
    #
    # On by default, matching Harbor's own e2b environment, which dispatches
    # every command with ``background=True``. Set False to have the SDK block
    # on the stream instead; note that reattaching is lossy (see
    # :meth:`_run_background`).
    background: bool = True
    # How many times to reattach before giving up.
    reconnect_attempts: int = 2

    def __post_init__(self) -> None:
        _validate_optional_number("exec.default_timeout_s", self.default_timeout_s, positive=False)
        _validate_optional_number("exec.request_timeout_s", self.request_timeout_s, positive=False)
        _validate_nonnegative_int("exec.reconnect_attempts", self.reconnect_attempts)


@dataclass(frozen=True)
class E2BOperationConfig:
    """Retry policy for transient SDK/transport failures."""

    retries: int = 2
    retry_delay_s: float = 0.5
    retry_max_delay_s: float = 8.0
    # Seconds after a create returns during which "not found" about the new sandbox means "not routable yet": in a
    # sandbox's first seconds a gateway node can briefly lose its route and answer 404 for a sandbox that runs. A kill
    # that finds nothing is repeated, and status() reports UNKNOWN rather than STOPPED. 0 turns this off.
    new_sandbox_grace_s: float = 15.0
    # Budget of one whole snapshot listing, as on OpenSandbox: a listing reads every snapshot the key can see.
    snapshot_list_timeout_s: float = 300.0

    def __post_init__(self) -> None:
        _validate_nonnegative_int("operations.retries", self.retries)
        _validate_nonnegative_number("operations.retry_delay_s", self.retry_delay_s)
        _validate_nonnegative_number("operations.retry_max_delay_s", self.retry_max_delay_s)
        _validate_nonnegative_number("operations.new_sandbox_grace_s", self.new_sandbox_grace_s)
        if not _is_finite_number(self.snapshot_list_timeout_s) or self.snapshot_list_timeout_s <= 0:
            raise ValueError("operations.snapshot_list_timeout_s must be > 0")


@dataclass(frozen=True)
class E2BSnapshotConfig:
    """Snapshot settings."""

    # Send the checkpointer's snapshot names to the service. E2B files a named snapshot as a template of that name
    # (an alias visible to the whole team), so names are off by default, which departs from the snapshot contract:
    # snapshots are then unnamed. With names on, a snapshot whose request fails or is cancelled is deleted by its
    # name, so one the service took without the caller learning its id does not stay (see the provider README).
    send_names: bool = False
    # Ask the service when ``list_snapshots`` is given a name prefix. The listing reads every snapshot the key can
    # see, and a checkpoint release waits for it, so it is off by default: a prefix then finds nothing and the
    # service is not asked, which departs from the snapshot contract. Turn it on with ``send_names`` where the
    # service's listing answers in time.
    list_by_name: bool = False
    # Create a sandbox from a snapshot with AgentENV's ``keepGuestClock`` extension parameter: the guest then keeps
    # the wall clock it had when the snapshot was taken, where the service otherwise sets it to the current time. A
    # harness that continues in the sandbox so never sees the clock jump over the time the snapshot sat unused. The
    # sandbox's clock lags real time by that much from then on, which a TLS check or a request signed with the time
    # can notice after a long gap. Sent only by ``create_from_snapshot``, with ``create.custom_extension_params``;
    # a template started with it would get its build-time clock. Off by default: only AgentENV knows the parameter.
    keep_guest_clock: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.send_names, bool):
            raise ValueError("snapshots.send_names must be a boolean")
        if not isinstance(self.list_by_name, bool):
            raise ValueError("snapshots.list_by_name must be a boolean")
        if not isinstance(self.keep_guest_clock, bool):
            raise ValueError("snapshots.keep_guest_clock must be a boolean")


@dataclass
class _Lease:
    sandbox: Any
    # Monotonic time the sandbox's own lifetime ends, or None for no limit.
    lifetime_end: float | None
    # Renewal rounds in a row that found no sandbox.
    not_found_rounds: int = 0


@dataclass(eq=False)
class _E2BSandboxState:
    """Idle-policy bookkeeping for a sandbox this provider created.

    Kept by sandbox ID because :meth:`E2BProvider.resume` replaces
    ``handle.raw``. Every field is touched only on the sandbox's own event loop.
    """

    # The sandbox's lifetime (``SandboxSpec.ttl_s`` or ``create.timeout_s``);
    # reapplied on every resume, because E2B's connect otherwise resets it to
    # the SDK default. With ``create.renew_ttl_s`` a resume applies one lease
    # instead, as :meth:`E2BProvider.resume` does.
    ttl_s: float | None
    # The handle create() returned. aclose() reaches the sandbox through it,
    # because a restore changes the E2B sandbox behind it.
    handle: SandboxHandle
    # Held across a pause, a resume or a kill, never across a command, so a
    # request waits out a transition already sent instead of hitting a sandbox
    # that the backend reports as mid-transition.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Requests currently running; the sandbox is never parked while nonzero.
    inflight: int = 0
    # True after a park was attempted and nothing has brought the sandbox back:
    # the next request does that first. A pause whose outcome is unknown sets
    # it too; connecting to a sandbox that is still running only extends its
    # lifetime.
    parked: bool = False
    # Bumped by every request and explicit pause/resume. An idle park applies
    # only to the idle period it was scheduled for.
    epoch: int = 0
    park_task: asyncio.Task | None = None
    # Idle parks past their idle wait; those are no longer cancelled.
    parking: int = 0
    closed: bool = False
    # Set once traffic that bypasses this provider may reach the sandbox (an
    # endpoint, or a handle serialized to another process). The provider can
    # then no longer tell when the sandbox is idle, so it stops parking it.
    pinned: bool = False
    # When the last park was confirmed; None while running or after a park
    # whose outcome is unknown.
    parked_at: float | None = None
    pauses: int = 0
    pause_s: float = 0.0
    resumes: int = 0
    resume_s: float = 0.0
    # Under suspend: the spec create() was given, which every restore creates
    # the sandbox from again.
    spec: SandboxSpec | None = None
    # Set while suspended: the snapshot is the sandbox, which no longer runs.
    # Implies ``parked``.
    snapshot_id: str | None = None
    # Snapshotted sandboxes whose kill failed; killed again after the next
    # restore and at close. One that stays alive still counts down its TTL.
    orphans: list[Any] = field(default_factory=list)
    # Snapshots no sandbox needs any more (restored from, or of a closed
    # sandbox) whose delete has not succeeded yet. Snapshots never expire, so
    # these are retried after every restore, at close and at aclose.
    stale_snapshots: list[str] = field(default_factory=list)
    suspends: int = 0
    suspend_s: float = 0.0
    restores: int = 0
    restore_s: float = 0.0


class E2BProvider:
    """Provider backed by the E2B Python SDK."""

    name = "e2b"
    # A snapshot saves memory and processes, and a sandbox created from it continues them.
    capabilities: ClassVar[SandboxCapabilities] = SandboxCapabilities(
        snapshot_keeps=frozenset({"files", "processes"}), network_rules=NETWORK_RULES
    )

    def network_options(
        self, rule: NetworkRule, hosts: Sequence[str], provider_options: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Apply a portable egress rule through E2B's existing network_policy adapter."""
        if rule == "inherit":
            return dict(provider_options)
        return {**provider_options, "network_policy": allowlist_policy(hosts)}

    def __init__(
        self,
        *,
        connection: E2BConnectionConfig | Mapping[str, Any] | None = None,
        create: E2BCreateConfig | Mapping[str, Any] | None = None,
        exec: E2BExecConfig | Mapping[str, Any] | None = None,
        operations: E2BOperationConfig | Mapping[str, Any] | None = None,
        attribution: AttributionConfig | Mapping[str, Any] | None = None,
        snapshots: E2BSnapshotConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self._connection = _config_from_mapping(E2BConnectionConfig, connection)
        self._create = _config_from_mapping(E2BCreateConfig, create)
        self._exec = _config_from_mapping(E2BExecConfig, exec)
        self._operations = _config_from_mapping(E2BOperationConfig, operations)
        self._attribution = _config_from_mapping(AttributionConfig, attribution)
        self._snapshots = _config_from_mapping(E2BSnapshotConfig, snapshots)
        self._warned_resource_specs: set[str] = set()
        self._leases: dict[str, _Lease] = {}
        self._lease_task: asyncio.Task[None] | None = None
        # Cleanup run off a cancel's path, which ``aclose`` waits for: kills of sandboxes whose create was
        # cancelled, and deletes of snapshots whose request returned no id.
        self._abandoned_creates: set[asyncio.Task[None]] = set()
        self._unreturned_snapshots: set[asyncio.Task[None]] = set()
        # Whether the warning about a task's network policy replacing ``create.network`` was logged.
        self._warned_network_replaced = False
        # Monotonic end of each new sandbox's grace period (``operations.new_sandbox_grace_s``), by sandbox id.
        self._new_until: dict[str, float] = {}
        # Sandboxes this provider created under an idle policy other than never.
        self._states: dict[str, _E2BSandboxState] = {}
        self._park_tasks: set[asyncio.Task] = set()

    # ---------------------------------------------------------------- helpers

    def _api_params(self) -> dict[str, Any]:
        """SDK ``ApiParams`` for connection-scoped calls; omitted keys fall back to env.

        Only ``create``/``connect``/``kill`` open a connection and accept these.
        Everything else runs against an already-connected sandbox -- see
        :meth:`_request_params`.
        """
        params = {key: getattr(self._connection, key) for key in _API_PARAM_KEYS}
        params = {key: value for key, value in params.items() if value is not None}
        if self._connection.request_timeout_s is not None:
            params["request_timeout"] = self._connection.request_timeout_s
        return params

    def _request_params(self) -> dict[str, Any]:
        """Return the request timeout; data-plane methods reject connection parameters."""
        if self._connection.request_timeout_s is None:
            return {}
        return {"request_timeout": self._connection.request_timeout_s}

    def _exec_request_timeout(self) -> float | None:
        """Return the E2B 2.36 stream-open timeout for command requests."""
        if self._exec.request_timeout_s is not None:
            return self._exec.request_timeout_s
        return self._connection.request_timeout_s

    def _resolve_template(self, spec: SandboxSpec) -> str:
        """Map a spec onto an E2B template.

        Precedence: ``provider_options.template`` -> ``create.template_map`` ->
        an unambiguous direct ``spec.image``. ``create.template`` is used only
        when ``spec.image`` is omitted; an unmapped image must not silently
        select an unrelated fallback template.

        Building a template from an image is provisioning, not part of starting
        a sandbox, so it lives in :mod:`nemo_gym.sandbox.providers.e2b.build`
        and never runs on this path.
        """
        options = self._provider_options(spec)
        option = options.get("template")
        if option is not None:
            if not isinstance(option, str) or not option:
                raise ValueError("E2B provider option 'template' must be a non-empty string")
            return option

        if spec.image:
            mapped = self._create.template_map.get(spec.image)
            if mapped:
                return str(mapped)
            if _DIRECT_TEMPLATE_RE.match(spec.image):
                return spec.image
            raise E2BCreateError(
                f"E2B starts sandboxes from a template name or ID, but SandboxSpec.image={spec.image!r} "
                "cannot be treated as an unambiguous direct template name. Map it with create.template_map, "
                "set provider_options.template (including for tagged names or template IDs), or build a "
                "template first with "
                "nemo_gym.sandbox.providers.e2b.build (its output is a ready-made template_map)."
            )

        if self._create.template:
            return self._create.template

        raise E2BCreateError(
            "No E2B template to start from: set SandboxSpec.image, provider_options.template, or create.template."
        )

    def _provider_options(self, spec: SandboxSpec) -> Mapping[str, Any]:
        options = spec.provider_options or {}
        if not isinstance(options, Mapping):
            raise SandboxProviderOptionTypeError("E2B provider_options must be a mapping")
        unknown = set(options) - _PROVIDER_OPTION_KEYS
        if unknown:
            raise ValueError(
                f"Unknown E2B provider option(s): {', '.join(sorted(unknown))}. "
                f"Supported: {', '.join(sorted(_PROVIDER_OPTION_KEYS))}"
            )
        requests = options.get("resource_requests")
        if requests is not None and requests != "limits" and not isinstance(requests, Mapping):
            raise SandboxProviderOptionTypeError(
                "E2B provider option 'resource_requests' must be a mapping or 'limits'"
            )
        return options

    def _check_resources(self, spec: SandboxSpec, template: str) -> None:
        """Surface resource requests E2B cannot honour per sandbox."""
        resources = spec.resources
        requested = {
            name: getattr(resources, name)
            for name in ("cpu", "memory_mib", "disk_gib", "gpu", "gpu_type")
            if getattr(resources, name, None) is not None
        }
        # Scheduling hints for other providers (OpenSandbox) are also fixed by the template here.
        # "limits" means requests equal to SandboxSpec.resources, which are already reported above.
        scheduling = (spec.provider_options or {}).get("resource_requests")
        if isinstance(scheduling, Mapping):
            requested.update({f"resource_requests.{name}": value for name, value in scheduling.items()})
        if not requested:
            return
        detail = ", ".join(f"{key}={value}" for key, value in sorted(requested.items()))
        message = (
            f"E2B fixes sandbox resources when the template is built, so {detail} requested for template "
            f"{template!r} cannot be applied at create time. The bundled builder can set cpu_count and "
            "memory_mb; disk_gib, gpu, and gpu_type require a suitable pre-built E2B template."
        )
        if self._create.strict_resources:
            raise E2BCreateError(message)
        if template not in self._warned_resource_specs:
            self._warned_resource_specs.add(template)
            global _resource_warning_logged
            if _resource_warning_logged:
                LOGGER.debug("%s", message)
            else:
                _resource_warning_logged = True
                LOGGER.warning("%s Later templates are logged at DEBUG.", message)

    async def _with_retries(
        self,
        factory: Callable[[], Awaitable[T]],
        *,
        operation: str,
        retry_timeouts: bool = False,
    ) -> T:
        """Retry transient failures with exponential backoff."""
        e2b = _require_e2b_sdk()
        # Never retry these: they are deterministic and retrying only adds latency.
        non_retryable_candidates = [
            getattr(e2b, "NotFoundException", None),
            getattr(e2b, "SandboxNotFoundException", None),
            getattr(e2b, "AuthenticationException", None),
            getattr(e2b, "InvalidArgumentException", None),
            # Let the caller choose a backoff window for 429s instead of
            # amplifying a deployment-wide limit with fast local retries.
            getattr(e2b, "RateLimitException", None),
        ]
        if not retry_timeouts:
            non_retryable_candidates.append(getattr(e2b, "TimeoutException", None))
        non_retryable = tuple(exc for exc in non_retryable_candidates if isinstance(exc, type))
        attempts = self._operations.retries + 1
        delay = self._operations.retry_delay_s
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            try:
                return await factory()
            except Exception as exc:  # noqa: BLE001 - transport/5xx errors are provider-specific
                # A sandbox the gateway could not reach is retried: these operations are idempotent. The SDK files it
                # under TimeoutException, which is otherwise final.
                if (isinstance(exc, non_retryable) and not _is_unreachable(exc, e2b)) or _is_not_found(exc, e2b):
                    raise
                last_exc = exc
                if attempt == attempts - 1:
                    break
                LOGGER.debug("e2b %s failed (attempt %d/%d): %s", operation, attempt + 1, attempts, exc)
                await asyncio.sleep(min(delay, self._operations.retry_max_delay_s))
                delay *= 2
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _sandbox(handle: SandboxHandle) -> Any:
        sandbox = handle.raw
        if sandbox is None:
            raise RuntimeError(f"Sandbox handle {handle.sandbox_id} carries no e2b sandbox object")
        return sandbox

    def _live_id(self, handle: SandboxHandle) -> str:
        """The ID of the sandbox behind ``handle``.

        Under ``idle_policy: suspend`` a restore replaces the sandbox and the handle keeps its own ID, so leases,
        the new-sandbox grace period and the service are addressed by this one.
        """
        if handle.raw is not None and handle.sandbox_id in self._states:
            return str(handle.raw.sandbox_id)
        return handle.sandbox_id

    # ------------------------------------------------------------- lifecycle

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        if spec.entrypoint:
            raise E2BCreateError(
                "SandboxSpec.entrypoint is not supported by the e2b provider; "
                "the E2B template defines the sandbox entrypoint"
            )
        template = self._resolve_template(spec)
        self._check_resources(spec, template)
        handle = await self._create_sandbox(spec, template, self._create.custom_extension_params)
        if self._create.idle_policy != "never":
            self._states[handle.sandbox_id] = _E2BSandboxState(
                ttl_s=spec.ttl_s if spec.ttl_s is not None else self._create.timeout_s, handle=handle, spec=spec
            )
            # The first command comes after the agent's first model call; until
            # then the sandbox would hold its resources for nothing.
            await self._after_request(handle, wait=True)
        return handle

    async def create_from_snapshot(self, snapshot_id: str, spec: SandboxSpec) -> SandboxHandle:
        """Create a sandbox from a snapshot: E2B starts it from the snapshot's template id.

        The sandbox resumes the snapshot's memory and processes, and with ``snapshots.keep_guest_clock`` its wall
        clock too. Raises ``SandboxSnapshotNotFoundError`` when the service has no such snapshot.
        """
        self._provider_options(spec)
        extension_params = self._create.custom_extension_params
        if self._snapshots.keep_guest_clock:
            # The parameters of a create replace the snapshot's, so the configured ones are sent along.
            extension_params = {**(extension_params or {}), "keepGuestClock": True}
        try:
            return await self._create_sandbox(spec, snapshot_id, extension_params)
        except E2BCreateError as error:
            if _is_not_found(error.__cause__, _require_e2b_sdk()) or _is_missing_template(error.__cause__):
                raise SandboxSnapshotNotFoundError(
                    f"E2B has no snapshot {snapshot_id!r}: {error.__cause__}", snapshot_id=snapshot_id
                ) from error
            raise

    async def _create_sandbox(
        self, spec: SandboxSpec, template: str, extension_params: Mapping[str, Any] | None = None
    ) -> SandboxHandle:
        lifetime_s = spec.ttl_s if spec.ttl_s is not None else self._create.timeout_s
        if lifetime_s is not None and (not _is_finite_number(lifetime_s) or lifetime_s <= 0):
            raise E2BCreateError("E2B sandbox ttl_s must be > 0")
        if spec.ready_timeout_s is not None and (
            not _is_finite_number(spec.ready_timeout_s) or spec.ready_timeout_s <= 0
        ):
            raise E2BCreateError("E2B sandbox ready_timeout_s must be > 0")
        timeout_s = lifetime_s
        if self._create.renew_ttl_s is not None:
            timeout_s = self._create.renew_ttl_s if lifetime_s is None else min(lifetime_s, self._create.renew_ttl_s)
        kwargs: dict[str, Any] = {
            "template": template,
            "timeout": max(1, math.ceil(timeout_s)) if timeout_s is not None else None,
            # Unset, egress is open unless a rule below denies it.
            "allow_internet_access": self._create.allow_internet_access is not False,
            "secure": self._create.secure,
            **self._api_params(),
        }
        if self._create.auto_resume is not None:
            kwargs["lifecycle"] = {
                "on_timeout": "pause" if self._create.auto_resume else "kill",
                "auto_resume": self._create.auto_resume,
            }
        if self._create.network:
            kwargs["network"] = {key: list(rules) for key, rules in self._create.network.items()}
        # A sandbox's own network policy overrides the provider-wide default.
        network_policy = (spec.provider_options or {}).get("network_policy")
        rule = self._create.network_rule
        if (
            network_policy is None
            and self._create.allow_internet_access is None
            and rule != "inherit"
            and not self._create.network
        ):
            # No policy of its own and no explicit allow_internet_access: ``create.network_rule`` applies.
            hosts = default_network_hosts(rule, self._create.allowed_hosts)
            network_policy = self.network_options(rule, hosts, {})["network_policy"]
        if network_policy is not None:
            if self._create.network and not self._warned_network_replaced:
                self._warned_network_replaced = True
                LOGGER.warning(
                    "a sandbox's network_policy replaces create.network entirely, including its deny_out and "
                    "allow_out rules; logged once per provider"
                )
            kwargs["network"] = _network_options(network_policy)
            kwargs["allow_internet_access"] = network_policy.get("defaultAction", "allow") == "allow"
        if spec.ready_timeout_s is not None:
            # E2B retains this on the returned sandbox connection. Subsequent
            # provider calls explicitly reapply connection.request_timeout_s
            # when configured; otherwise the SDK-retained value remains.
            kwargs["request_timeout"] = float(spec.ready_timeout_s)
        if spec.env:
            kwargs["envs"] = {str(k): str(v) for k, v in spec.env.items()}
        # Job attribution (team / user / workload / run) makes every sandbox findable through the list API's
        # metadata filter. Explicit spec keys win over it.
        metadata = {**self._attribution.metadata(), **spec.metadata}
        if metadata:
            kwargs["metadata"] = {str(k): str(v) for k, v in metadata.items()}

        e2b = _require_e2b_sdk()
        try:
            # Creating a sandbox is not idempotent. Retrying an ambiguous
            # transport failure can leak the first, billable sandbox.
            if extension_params is None:
                sandbox = await e2b.AsyncSandbox.create(**kwargs)
            else:
                sandbox = await self._create_with_extension_params(e2b, kwargs, extension_params)
        except Exception as exc:
            raise E2BCreateError(f"Failed to create e2b sandbox from template {template!r}: {exc}") from exc

        # Before the reachability probe, so the probe, a kill after it fails, and a restore's first commands are all
        # covered.
        self._start_grace(str(sandbox.sandbox_id))
        self._hold_lease(sandbox, lifetime_s)
        try:
            if self._create.reachable_timeout_s is not None:
                try:
                    await self._wait_reachable(sandbox, self._create.reachable_timeout_s)
                except Exception as exc:
                    LOGGER.warning(
                        "e2b sandbox %s did not become reachable within %gs: %r",
                        sandbox.sandbox_id,
                        self._create.reachable_timeout_s,
                        exc,
                    )
                    await self._cleanup_failed_create(sandbox, "unreachable")
                    raise E2BCreateError(
                        f"e2b sandbox {sandbox.sandbox_id} from template {template!r} was created but could not "
                        f"be reached within {self._create.reachable_timeout_s:g}s: {exc}"
                    ) from exc
            if self._create.restore_login_env:
                # Also on a sandbox created from a snapshot, which has the hook already: writing it again is
                # harmless, and it covers snapshots taken without it.
                try:
                    await self._write_login_env_hook(sandbox)
                except Exception as exc:
                    await self._cleanup_failed_create(sandbox, "login-shell hook not written")
                    raise E2BCreateError(
                        f"e2b sandbox {sandbox.sandbox_id} from template {template!r} was created but its "
                        f"login-shell hook {_LOGIN_ENV_HOOK_PATH} could not be written: {exc}"
                    ) from exc
        except asyncio.CancelledError:
            # The caller gets no handle. Stop renewing at once and kill off the cancel's path, so the cancel is not
            # held up by the kill's retries. A kill that never runs leaves the sandbox to its lease timeout.
            self._leases.pop(str(sandbox.sandbox_id), None)
            self._run_cleanup(
                self._cleanup_failed_create(sandbox, "create cancelled"),
                f"e2b-abandoned-create-cleanup:{sandbox.sandbox_id}",
                self._abandoned_creates,
            )
            raise
        return SandboxHandle(sandbox_id=sandbox.sandbox_id, provider_name=self.name, raw=sandbox)

    @staticmethod
    def _run_cleanup(cleanup: Coroutine[Any, Any, None], name: str, tasks: set[asyncio.Task[None]]) -> None:
        """Run ``cleanup`` as a task of its own in ``tasks``, off the path of the cancel that made it necessary."""
        task = asyncio.create_task(cleanup, name=name)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _write_login_env_hook(self, sandbox: Any) -> None:
        """Write the login-shell hook, waiting out a "not found" about a sandbox still in its grace period."""
        e2b = _require_e2b_sdk()
        while True:
            try:
                await self._with_retries(
                    lambda: sandbox.files.write(
                        _LOGIN_ENV_HOOK_PATH, _LOGIN_ENV_HOOK, user="root", **self._request_params()
                    ),
                    operation="write login-shell hook",
                )
                return
            except Exception as exc:
                not_routable = _is_not_found(exc, e2b) or isinstance(exc, json.JSONDecodeError)
                if not (not_routable and self._in_grace(str(sandbox.sandbox_id))):
                    raise
                LOGGER.info("e2b sandbox %s not routable yet (%r); writing its hook again", sandbox.sandbox_id, exc)
                await asyncio.sleep(NEW_SANDBOX_RETRY_S)

    async def _cleanup_failed_create(self, sandbox: Any, reason: str) -> None:
        """Kill a new sandbox the caller will not get; the lease or its timeout ends one the kill misses."""
        self._leases.pop(str(sandbox.sandbox_id), None)
        try:
            await self._stop(sandbox, str(sandbox.sandbox_id))
        except Exception as kill_error:  # noqa: BLE001 - the lease or timeout still ends it
            LOGGER.warning("could not kill e2b sandbox %s (%s): %r", sandbox.sandbox_id, reason, kill_error)

    async def _create_with_extension_params(
        self, e2b: Any, kwargs: dict[str, Any], extension_params: Mapping[str, Any]
    ) -> Any:
        """Create through ``POST /sandboxes``, adding ``customExtensionParams``.

        The POST goes through the SDK's own API client, so it gets the URL, auth
        headers, proxy, timeout and HTTP transport of ``AsyncSandbox.create``,
        and like it is never replayed. ``AsyncSandbox.connect`` then attaches;
        it also returns the envd access token a secure sandbox needs.
        """
        config = e2b.ConnectionConfig(**{**self._api_params(), "request_timeout": kwargs.get("request_timeout")})
        body: dict[str, Any] = {
            "templateID": kwargs["template"],
            "timeout": kwargs["timeout"],
            "secure": kwargs["secure"],
            "allow_internet_access": kwargs["allow_internet_access"],
            "envVars": kwargs.get("envs", {}),
            "metadata": kwargs.get("metadata", {}),
            "customExtensionParams": dict(extension_params),
        }
        if "network" in kwargs:
            body["network"] = {_NETWORK_API_KEYS[key]: rules for key, rules in kwargs["network"].items()}
        if "lifecycle" in kwargs:
            # The SDK's wire form of the lifecycle, so both create paths time out alike.
            body["autoPause"] = kwargs["lifecycle"]["auto_resume"]
            body["autoResume"] = {"enabled": kwargs["lifecycle"]["auto_resume"]}
        client = e2b.api.client_async.get_api_client(config).get_async_httpx_client()
        response = await client.post("/sandboxes", json=body)
        if response.status_code >= 300:
            error = E2BCreateError(f"POST /sandboxes returned HTTP {response.status_code}: {response.text[:500]}")
            # Read by ``create_from_snapshot`` to tell a missing snapshot from another refusal.
            error.status_code = response.status_code
            raise error
        sandbox_id = response.json()["sandboxID"]
        try:
            # Pass the create timeout: connect otherwise applies the SDK default.
            return await self._with_retries(
                lambda: e2b.AsyncSandbox.connect(sandbox_id, timeout=kwargs["timeout"], **self._api_params()),
                operation="connect",
            )
        except asyncio.CancelledError:
            # Off the cancel's path: a cancel scope would cancel a kill awaited here too.
            self._run_cleanup(
                self._kill_unattached(e2b, sandbox_id, "a cancelled connect"),
                f"e2b-abandoned-create-cleanup:{sandbox_id}",
                self._abandoned_creates,
            )
            raise
        except Exception:
            # The caller gets no handle to close this sandbox, so stop it here.
            await self._kill_unattached(e2b, sandbox_id, "a failed connect")
            raise

    async def _kill_unattached(self, e2b: Any, sandbox_id: str, after: str) -> None:
        """Kill a sandbox ``POST /sandboxes`` created that no SDK object is attached to."""
        try:
            await e2b.AsyncSandbox.kill(sandbox_id, **self._api_params())
        except Exception as kill_exc:  # noqa: BLE001 - best effort; the sandbox TTL is the backstop
            LOGGER.warning("Could not kill e2b sandbox %s after %s: %s", sandbox_id, after, kill_exc)

    async def _wait_reachable(self, sandbox: Any, timeout_s: float) -> None:
        """Run a no-op command until the gateway reaches ``sandbox``.

        "Could not be reached" (502) and "not found" (404, including one whose body the SDK cannot parse) are waited
        out: in a new sandbox's first seconds a gateway node can answer either for a sandbox that runs. The command
        does nothing, so running it again is always safe, unlike the caller's own commands.
        """
        e2b = _require_e2b_sdk()
        deadline = monotonic() + timeout_s
        delay = REACHABLE_RETRY_DELAY_S
        attempts = 0
        while True:
            attempts += 1
            try:
                await sandbox.commands.run(
                    cmd="true",
                    timeout=REACHABLE_PROBE_TIMEOUT_S,
                    request_timeout=self._exec_request_timeout(),
                )
            except Exception as exc:
                not_found = _is_not_found(exc, e2b) or isinstance(exc, json.JSONDecodeError)
                if not (_is_unreachable(exc, e2b) or not_found) or monotonic() + delay > deadline:
                    raise
                if not_found:
                    LOGGER.info("e2b sandbox %s not routable yet (%r); probing again", sandbox.sandbox_id, exc)
                await asyncio.sleep(delay)
                delay = min(delay * 2, REACHABLE_RETRY_MAX_DELAY_S)
                continue
            if attempts > 1:
                LOGGER.info("e2b sandbox %s became reachable after %d attempts", sandbox.sandbox_id, attempts)
            return

    # ------------------------------------------------------------------ lease

    def _hold_lease(self, sandbox: Any, lifetime_s: float | None) -> None:
        if self._create.renew_ttl_s is None:
            return
        lifetime_end = None if lifetime_s is None else monotonic() + lifetime_s
        self._leases[str(sandbox.sandbox_id)] = _Lease(sandbox=sandbox, lifetime_end=lifetime_end)
        if self._lease_task is None or self._lease_task.done():
            self._lease_task = asyncio.create_task(self._lease_renewal_loop(), name="e2b-lease-renewal")

    async def _lease_renewal_loop(self) -> None:
        """Renew every held lease each third of a lease, until none is held."""
        assert self._create.renew_ttl_s is not None
        while self._leases:
            await asyncio.sleep(self._create.renew_ttl_s / 3)
            await self._renew_leases()

    async def _renew_leases(self) -> None:
        """Renew every held lease once: ``LEASE_RENEW_CONCURRENCY`` at a time, each within ``LEASE_RENEW_TIMEOUT_S``.

        A renewal that takes a slot frees it for the next one waiting, so a slow renewal holds up no other.
        """
        slots = asyncio.Semaphore(LEASE_RENEW_CONCURRENCY)

        async def renew(sandbox_id: str, lease: _Lease) -> None:
            async with slots:
                try:
                    # The whole renewal, with the lookup a reply the SDK cannot parse leads to.
                    async with asyncio.timeout(LEASE_RENEW_TIMEOUT_S):
                        await self._renew_lease(sandbox_id, lease)
                except TimeoutError:
                    LOGGER.warning(
                        "e2b lease renewal for sandbox %s did not finish within %gs; retrying next round",
                        sandbox_id,
                        LEASE_RENEW_TIMEOUT_S,
                    )

        await asyncio.gather(*(renew(sandbox_id, lease) for sandbox_id, lease in list(self._leases.items())))

    async def _renew_lease(self, sandbox_id: str, lease: _Lease) -> None:
        assert self._create.renew_ttl_s is not None
        if self._leases.get(sandbox_id) is not lease:
            return  # closed or dropped since this round began
        timeout_s = self._create.renew_ttl_s
        if lease.lifetime_end is not None:
            remaining = lease.lifetime_end - monotonic()
            if remaining <= 0:
                # Its lifetime is over: it ends at its current timeout.
                self._leases.pop(sandbox_id, None)
                return
            timeout_s = min(timeout_s, remaining)
        try:
            await lease.sandbox.set_timeout(max(1, math.ceil(timeout_s)), **self._request_params())
        except Exception as error:  # noqa: BLE001 - a failed renewal is retried at the next round
            if _DYING_STATE.search(str(error)):
                LOGGER.info("e2b sandbox %s is being killed; stopping its lease", sandbox_id)
                self._leases.pop(sandbox_id, None)
                return
            gone = _is_not_found(error, _require_e2b_sdk()) or await self._gone_behind_unparsed_reply(
                error, sandbox_id
            )
            if gone and not self._in_grace(sandbox_id):
                lease.not_found_rounds += 1
                if lease.not_found_rounds < LEASE_NOT_FOUND_ROUNDS:
                    # A gateway replica can answer "not found" for a sandbox that runs (see KILL_RECHECK_DELAY_S),
                    # and the lease outlasts a missed round.
                    LOGGER.info("e2b sandbox %s not found on a lease renewal; checking again next round", sandbox_id)
                    return
                LOGGER.info("e2b sandbox %s is gone; stopping its lease", sandbox_id)
                self._leases.pop(sandbox_id, None)
                return
            LOGGER.warning("e2b lease renewal failed for sandbox %s; retrying next round: %r", sandbox_id, error)
        else:
            lease.not_found_rounds = 0

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        """Return a descriptor for attaching to this sandbox from another process.

        Under an idle policy the sandbox stays running from then on: this
        provider cannot see the other process's requests.
        """
        if handle.sandbox_id not in self._states:
            return {"sandbox_id": handle.sandbox_id}
        await self._keep_running(handle)
        # The sandbox behind the handle, which a restore may have replaced.
        return {"sandbox_id": self._live_id(handle)}

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        """Attach to the sandbox described by ``descriptor``.

        E2B's public connect API applies its default sandbox timeout when none
        is supplied, so attaching may renew a sandbox that is close to expiry.
        """
        e2b = _require_e2b_sdk()
        sandbox_id = str(descriptor["sandbox_id"])
        sandbox = await self._with_retries(
            lambda: e2b.AsyncSandbox.connect(sandbox_id, **self._api_params()),
            operation="connect",
        )
        return SandboxHandle(sandbox_id=str(sandbox.sandbox_id), provider_name=self.name, raw=sandbox)

    async def endpoint(self, handle: SandboxHandle, port: int) -> SandboxEndpoint:
        """Resolve a declared service port to a caller-reachable endpoint.

        E2B deployments publish sandbox ports in one of two shapes, and the
        endpoint differs accordingly:

        ``hostname``
            One DNS name per port, ``{port}-{sandbox_id}.{domain}``. The caller
            dials it directly, so no headers are needed.
        ``gateway``
            A single origin fronts every sandbox and every port, and the proxy
            picks the target from request headers. A self-hosted deployment
            without wildcard DNS for sandbox subdomains uses this, and points
            ``sandbox_url`` at that origin. The SDK mints ``X-Access-Token``
            and ``E2b-Sandbox-Id`` per sandbox and sets ``E2b-Sandbox-Port`` to
            envd's own port, so the target port must be re-pointed here.

        ``auto`` selects ``gateway`` exactly when a sandbox URL is configured,
        which is the same signal the SDK uses to decide that one origin serves
        every sandbox.

        The returned headers are the caller's to send verbatim. ``X-Access-Token``
        is minted per sandbox and is not the deployment's API key.

        Under an idle policy the sandbox stays running from then on: traffic to
        the endpoint bypasses this provider.
        """
        if isinstance(port, bool) or not isinstance(port, int):
            raise ValueError(f"Invalid sandbox TCP port: {port!r}")
        if port < 1 or port > 65535:
            raise ValueError(f"Sandbox TCP port must be between 1 and 65535, got {port}")

        await self._keep_running(handle)
        sandbox = self._sandbox(handle)
        connection_config = getattr(sandbox, "connection_config", None)
        if connection_config is None:
            raise RuntimeError(f"Sandbox {handle.sandbox_id} exposes no e2b connection config")

        mode = self._connection.port_routing
        if mode == "auto":
            # Mirror ConnectionConfig's own resolution order rather than reading
            # its private attribute: an explicit config value, else the SDK env var.
            configured_sandbox_url = self._connection.sandbox_url or os.environ.get("E2B_SANDBOX_URL")
            mode = "gateway" if configured_sandbox_url else "hostname"

        if mode == "hostname":
            scheme = self._connection.port_scheme or ("http" if connection_config.debug else "https")
            return SandboxEndpoint(endpoint=f"{scheme}://{sandbox.get_host(port)}")

        base_url = connection_config.get_sandbox_url(sandbox.sandbox_id, sandbox.sandbox_domain)
        try:
            headers = dict(connection_config.sandbox_headers)
        except AttributeError as exc:
            raise RuntimeError(
                "Gateway port routing needs ConnectionConfig.sandbox_headers, which this "
                f"e2b SDK does not expose. Install '{E2B_SDK_CONSTRAINT}', "
                "or set connection.port_routing to 'hostname'."
            ) from exc
        headers["E2b-Sandbox-Port"] = str(port)
        return SandboxEndpoint(endpoint=base_url, headers=headers)

    async def pause(self, handle: SandboxHandle) -> None:
        """Pause the sandbox through the E2B SDK without replaying failed requests.

        Under an idle policy, requests in flight finish first (pausing would
        cut them off), and the next request resumes the sandbox.
        """
        state = self._states.get(handle.sandbox_id)
        if state is None:
            if await self._sandbox(handle).pause(**self._request_params()) is False:
                # The SDK maps every 409 to False. AgentENV sends 409 during a snapshot or fork, which status
                # reports as paused although the VM then runs again, so no 409 counts as paused.
                raise RuntimeError(
                    f"e2b sandbox {handle.sandbox_id!r} refused pause with 409 Conflict (already paused or busy); "
                    "check status()"
                )
            return
        self._sandbox(handle)
        self._cancel_pending_park(state)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _PAUSE_DRAIN_TIMEOUT_S
        while True:
            async with state.lock:
                self._sandbox(handle)
                if not state.inflight:
                    state.epoch += 1
                    if not await self._park_locked(handle, state, reason="pause()"):
                        raise RuntimeError(
                            f"e2b sandbox {handle.sandbox_id!r} refused pause with 409 Conflict (already paused or "
                            "busy); check status()"
                        )
                    return
            if loop.time() >= deadline:
                raise RuntimeError(f"e2b sandbox {handle.sandbox_id!r} still has requests in flight; not pausing")
            await asyncio.sleep(0.1)

    async def resume(self, handle: SandboxHandle) -> None:
        """Resume the sandbox and replace its SDK handle only after success."""
        state = self._states.get(handle.sandbox_id)
        if state is None:
            await self._reconnect(handle, lifetime_s=self._create.timeout_s)
            return
        self._cancel_pending_park(state)
        async with state.lock:
            self._sandbox(handle)
            state.epoch += 1
            await self._unpark_locked(handle, state, reason="resume()")

    async def _reconnect(self, handle: SandboxHandle, *, lifetime_s: float | None) -> None:
        """Connect to a paused sandbox, giving it ``lifetime_s`` again (one lease, when leased)."""
        sandbox = self._sandbox(handle)
        e2b = _require_e2b_sdk()
        params = self._api_params()
        # Keep the request timeout the SDK retained from create (ready_timeout_s).
        params.setdefault("request_timeout", sandbox.connection_config.request_timeout)
        # Resume restarts the sandbox lifetime, which is the SDK's 300 s default without a timeout.
        timeout_s = lifetime_s
        # The sandbox behind the handle, which a restore may have replaced.
        live_id = self._live_id(handle)
        lease = self._leases.get(live_id)
        if self._create.renew_ttl_s is not None:
            # A leased sandbox resumes with one lease, as it was created, and never past its own lifetime: a
            # process that dies after the resume must not leave it running for the full lifetime.
            timeout_s = self._create.renew_ttl_s
            if lease is not None and lease.lifetime_end is not None:
                timeout_s = min(timeout_s, lease.lifetime_end - monotonic())
        handle.raw = await e2b.AsyncSandbox.connect(
            live_id,
            timeout=max(1, math.ceil(timeout_s)) if timeout_s is not None else None,
            **params,
        )
        if lease is not None and self._leases.get(live_id) is lease:
            # Renewals go through the SDK object this resume returned.
            lease.sandbox = handle.raw

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        sandbox = self._sandbox(handle)
        state = self._states.get(handle.sandbox_id)
        if state is not None and state.snapshot_id is not None:
            # Suspended: the sandbox lives on as a snapshot; the last one is gone.
            return SandboxStatus.PAUSED
        return await self._sandbox_status(sandbox, self._live_id(handle))

    async def _sandbox_status(self, sandbox: Any, sandbox_id: str) -> SandboxStatus:
        """The service's state of one SDK sandbox."""
        e2b = _require_e2b_sdk()
        not_found = tuple(
            exc
            for exc in (getattr(e2b, "SandboxNotFoundException", None), getattr(e2b, "NotFoundException", None))
            if isinstance(exc, type)
        )
        try:
            # Control-plane status avoids waking paused sandboxes with a health check.
            info = await sandbox.get_info(**self._request_params())
        except not_found:
            # A new sandbox the gateway cannot route yet is not known to be stopped.
            return SandboxStatus.UNKNOWN if self._in_grace(sandbox_id) else SandboxStatus.STOPPED
        except Exception:  # noqa: BLE001 - status must not raise for transient issues
            return SandboxStatus.UNKNOWN
        return {"running": SandboxStatus.RUNNING, "paused": SandboxStatus.PAUSED}.get(
            info.state, SandboxStatus.UNKNOWN
        )

    async def close(self, handle: SandboxHandle) -> None:
        state = self._states.get(handle.sandbox_id)
        if state is None:
            # A no-op for a handle already closed.
            await self._close_sandbox(handle)
            return
        state.closed = True
        self._cancel_pending_park(state)
        try:
            # A pause or resume already sent finishes first; killing under it
            # would only collide with the transition.
            async with state.lock:
                if state.snapshot_id is None:
                    await self._close_sandbox(handle)
                else:
                    # Suspended: nothing runs; the snapshot is all that is left.
                    state.stale_snapshots.append(state.snapshot_id)
                    state.snapshot_id = None
                    handle.raw = None
                await self._kill_orphans(state)
                if not await self._delete_stale_snapshots(state):
                    # Snapshots never expire: keep the state, so close() or aclose() tries again.
                    raise RuntimeError(
                        f"e2b: could not delete snapshots {', '.join(state.stale_snapshots)} of sandbox "
                        f"{handle.sandbox_id}; close() can be retried"
                    )
        except BaseException:
            state.closed = False
            raise
        self._states.pop(handle.sandbox_id, None)
        LOGGER.debug(
            "e2b: closed %s after %d pauses (%.1fs), %d resumes (%.1fs), %d suspends (%.1fs) and %d restores (%.1fs)",
            handle.sandbox_id,
            state.pauses,
            state.pause_s,
            state.resumes,
            state.resume_s,
            state.suspends,
            state.suspend_s,
            state.restores,
            state.restore_s,
        )

    async def _close_sandbox(self, handle: SandboxHandle) -> None:
        """Kill the sandbox in any state; clear the handle only after confirmed cleanup."""
        sandbox = handle.raw
        if sandbox is None:
            return
        live_id = self._live_id(handle)
        self._leases.pop(live_id, None)
        await self._stop(sandbox, live_id)
        handle.raw = None

    async def _stop(self, sandbox: Any, sandbox_id: str) -> None:
        """Kill a sandbox, making sure a "not found" really means it is gone.

        During the new-sandbox grace period, a kill that finds nothing is repeated until it finds the sandbox or the
        period ends. After it, a kill that finds nothing is checked again once: a gateway replica that has not seen the
        sandbox can answer "not found" for one that still runs.
        """
        e2b = _require_e2b_sdk()
        not_found = tuple(
            exc
            for exc in (getattr(e2b, "SandboxNotFoundException", None), getattr(e2b, "NotFoundException", None))
            if isinstance(exc, type)
        )
        while await self._kill(sandbox, not_found) is False:
            if not self._in_grace(sandbox_id):
                break
            LOGGER.info("e2b kill did not find new sandbox %s yet; retrying", sandbox_id)
            await asyncio.sleep(NEW_SANDBOX_RETRY_S)
        else:  # killed
            self._new_until.pop(sandbox_id, None)
            return
        # The kill found nothing after the grace period: look once more.
        await asyncio.sleep(KILL_RECHECK_DELAY_S)
        if await self._sandbox_status(sandbox, sandbox_id) is SandboxStatus.RUNNING:
            LOGGER.warning("e2b sandbox %s still runs after a kill that did not find it; killing again", sandbox_id)
            await self._kill(sandbox, not_found)
        else:
            LOGGER.debug("e2b sandbox %s already gone on close", sandbox_id)
        self._new_until.pop(sandbox_id, None)

    async def _kill(self, sandbox: Any, not_found: tuple[type[BaseException], ...]) -> bool:
        """Kill a sandbox; False when the service did not find it.

        A reply the SDK cannot parse (an empty or plain-text 404) also counts as "not found": during the new-sandbox
        grace period without a lookup, so the caller retries, and after it only when a lookup confirms the 404.
        """
        try:
            killed = await self._with_retries(
                lambda: sandbox.kill(**self._api_params()),
                operation="kill",
                retry_timeouts=True,
            )
        except not_found:
            return False
        except Exception as error:
            if isinstance(error, json.JSONDecodeError) and self._in_grace(sandbox.sandbox_id):
                return False
            if await self._gone_behind_unparsed_reply(error, sandbox.sandbox_id):
                return False
            raise
        return killed is not False

    def _start_grace(self, sandbox_id: str) -> None:
        if self._operations.new_sandbox_grace_s > 0:
            now = monotonic()
            # Forget the periods that ended: a sandbox closed elsewhere, or never closed, is not looked up again.
            for ended in [known for known, until in self._new_until.items() if until <= now]:
                del self._new_until[ended]
            self._new_until[sandbox_id] = now + self._operations.new_sandbox_grace_s

    def _in_grace(self, sandbox_id: str) -> bool:
        """Whether ``sandbox_id`` is still in its new-sandbox grace period; forgets one whose period has ended."""
        until = self._new_until.get(sandbox_id)
        if until is None:
            return False
        if monotonic() < until:
            return True
        del self._new_until[sandbox_id]
        return False

    async def _gone_behind_unparsed_reply(
        self, error: BaseException, sandbox_id: str, *, path: str | None = None
    ) -> bool:
        """Whether ``error`` is a reply the SDK could not parse about a sandbox the service no longer has.

        ``path`` looks up another resource instead, such as a snapshot's template.

        AgentENV answers a request about a sandbox it no longer has with a 404 whose body is empty, and the SDK parses
        the body before it checks the status, so the not-found arrives as a ``JSONDecodeError`` instead of the SDK's
        not-found exception. Only for such an error is the sandbox looked up; a 404 there settles it. Any other answer,
        or a lookup that fails, leaves the original error to the caller.
        """
        if not isinstance(error, json.JSONDecodeError):
            return False
        e2b = _require_e2b_sdk()
        client = e2b.api.client_async.get_api_client(e2b.ConnectionConfig(**self._api_params()))
        try:
            response = await client.get_async_httpx_client().get(path or f"/sandboxes/{sandbox_id}")
        except Exception:  # noqa: BLE001 - an unknown answer keeps the original error
            return False
        return response.status_code == 404

    async def aclose(self) -> None:
        """Wait out idle parks already sent, clean up after sandboxes nobody closed, and stop renewing leases.

        Sandboxes own their connections. Running sandboxes are left to their
        TTL, as without an idle policy.
        """
        for state in self._states.values():
            self._cancel_pending_park(state)
        loop = asyncio.get_running_loop()
        parks = [task for task in self._park_tasks if task.get_loop() is loop]
        if parks:
            await asyncio.gather(*parks, return_exceptions=True)
        suspended = [state for state in self._states.values() if state.snapshot_id is not None]
        # Whether a paused sandbox counts down its TTL depends on the backend, so nothing else may reclaim it.
        paused = [
            state
            for state in self._states.values()
            if state.parked and state.snapshot_id is None and not state.closed and state.handle.raw is not None
        ]
        if paused:
            LOGGER.warning("e2b: provider closed with %d sandboxes paused; killing them", len(paused))
            for state in paused:
                async with state.lock:
                    try:
                        await self._close_sandbox(state.handle)
                    except Exception as exc:  # noqa: BLE001 - shutdown goes on to the other sandboxes
                        LOGGER.warning("e2b: could not kill paused sandbox %s: %s", state.handle.sandbox_id, exc)
        # Only this provider knows which snapshot holds which suspended
        # sandbox, and snapshots do not expire, so delete those nobody closed.
        if suspended:
            LOGGER.warning(
                "e2b: provider closed with %d sandboxes suspended; deleting their snapshots", len(suspended)
            )
            for state in suspended:
                if await self._delete_snapshot(state.snapshot_id):
                    state.snapshot_id = None
        for state in self._states.values():
            await self._delete_stale_snapshots(state)
            if state.orphans:
                await self._kill_orphans(state)
        self._leases.clear()
        if self._lease_task is not None:
            self._lease_task.cancel()
            await asyncio.gather(self._lease_task, return_exceptions=True)
            self._lease_task = None
        self._new_until.clear()
        cleanups = self._abandoned_creates | self._unreturned_snapshots
        if cleanups:
            # Bounded: a kill still running after this leaves its sandbox to the lease timeout.
            _, pending = await asyncio.wait(cleanups, timeout=CLEANUP_DRAIN_TIMEOUT_S)
            if pending:
                LOGGER.warning(
                    "e2b cleanup did not finish within %gs and is abandoned: %s",
                    CLEANUP_DRAIN_TIMEOUT_S,
                    ", ".join(sorted(task.get_name() for task in pending)),
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    # ------------------------------------------------------------ idle policy

    @contextlib.asynccontextmanager
    async def _in_flight(self, handle: SandboxHandle) -> AsyncIterator[Any]:
        """Hold a request on the sandbox, bringing it back first if it was parked.

        Yields the SDK sandbox to use. An idle park still waiting out its delay
        is dropped; one already sent is waited out on the lock. While a request
        is held the sandbox is never parked.
        """
        state = self._states.get(handle.sandbox_id)
        if state is None:
            yield self._sandbox(handle)
            return
        self._cancel_pending_park(state)
        async with state.lock:
            self._sandbox(handle)
            state.epoch += 1
            if state.parked:
                action = "restored" if state.snapshot_id is not None else "resumed"
                try:
                    await self._unpark_locked(handle, state, reason="request")
                except Exception as exc:
                    raise E2BResumeError(f"e2b sandbox {handle.sandbox_id} could not be {action}: {exc}") from exc
            state.inflight += 1
        try:
            yield self._sandbox(handle)
        finally:
            state.inflight -= 1

    async def _keep_running(self, handle: SandboxHandle) -> None:
        """Bring a parked sandbox back and stop parking it for good."""
        state = self._states.get(handle.sandbox_id)
        if state is None:
            return
        state.pinned = True
        async with self._in_flight(handle):
            pass

    def _cancel_pending_park(self, state: _E2BSandboxState) -> None:
        """Cancel an idle park that is still waiting out its delay."""
        task = state.park_task
        if task is not None and not task.done() and state.parking == 0:
            task.cancel()
            state.park_task = None

    async def _after_request(self, handle: SandboxHandle, *, wait: bool) -> None:
        """Schedule the idle park that follows create or a request.

        The park always runs in its own task, shielded from the caller: a pause
        cancelled client-side can leave the sandbox mid-transition with nothing
        to finish it. With no idle delay and ``wait`` set, the caller waits for
        it.
        """
        state = self._states.get(handle.sandbox_id)
        if state is None or state.closed or state.pinned:
            return
        self._cancel_pending_park(state)
        task = asyncio.get_running_loop().create_task(self._park_after(handle, state, state.epoch))
        state.park_task = task
        self._park_tasks.add(task)
        task.add_done_callback(self._park_tasks.discard)
        if wait and self._create.idle_timeout_s <= 0:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
                # A newer request superseded the park.

    async def _park_after(self, handle: SandboxHandle, state: _E2BSandboxState, epoch: int) -> None:
        delay = self._create.idle_timeout_s
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        state.parking += 1
        try:
            async with state.lock:
                if (
                    state.closed
                    or state.pinned
                    or state.inflight
                    or state.parked
                    or state.epoch != epoch
                    or handle.raw is None
                ):
                    return
                await self._park_locked(handle, state, reason="idle")
        except Exception as exc:  # noqa: BLE001 - a background task must not die silently
            # A failed park costs capacity, not correctness.
            LOGGER.warning("e2b: idle park of %s failed: %s", handle.sandbox_id, exc)
        finally:
            state.parking -= 1

    async def _park_locked(self, handle: SandboxHandle, state: _E2BSandboxState, *, reason: str) -> bool:
        """Pause or suspend the sandbox; the caller holds ``state.lock`` with nothing in flight.

        Returns whether the sandbox is now parked. An exception leaves the
        outcome unknown, so the next request reconnects first.
        """
        if self._create.idle_policy == "suspend":
            return await self._suspend_locked(handle, state, reason=reason)
        if state.parked and state.parked_at is not None:
            # Already paused by an idle park; a second pause would only get a 409. A pause whose outcome is
            # unknown sets no ``parked_at``, so it is sent again.
            return True
        loop = asyncio.get_running_loop()
        started = loop.time()
        sandbox = self._sandbox(handle)
        try:
            if await sandbox.pause(**self._request_params()) is False:
                # A 409, which pause() also never counts as paused: the sandbox keeps running.
                LOGGER.warning("e2b: pause of %s (%s) was refused; it keeps running", handle.sandbox_id, reason)
                return False
        except BaseException:
            state.parked = True
            raise
        elapsed = loop.time() - started
        state.parked = True
        state.parked_at = loop.time()
        state.pauses += 1
        state.pause_s += elapsed
        LOGGER.debug("e2b: paused %s (%s) in %.2fs", handle.sandbox_id, reason, elapsed)
        return True

    async def _unpark_locked(self, handle: SandboxHandle, state: _E2BSandboxState, *, reason: str) -> None:
        """Reconnect to a paused sandbox with its own lifetime; the caller holds ``state.lock``.

        A suspended sandbox is restored from its snapshot instead.
        """
        if state.snapshot_id is not None:
            await self._restore_locked(handle, state, reason=reason)
            return
        loop = asyncio.get_running_loop()
        started = loop.time()
        await self._reconnect(handle, lifetime_s=state.ttl_s)
        elapsed = loop.time() - started
        parked_for = loop.time() - state.parked_at if state.parked_at is not None else 0.0
        state.parked = False
        state.parked_at = None
        state.resumes += 1
        state.resume_s += elapsed
        LOGGER.debug(
            "e2b: resumed %s (%s) in %.2fs after %.1fs paused", handle.sandbox_id, reason, elapsed, parked_for
        )

    async def _suspend_locked(self, handle: SandboxHandle, state: _E2BSandboxState, *, reason: str) -> bool:
        """Snapshot the sandbox to durable storage, then kill it.

        The caller holds ``state.lock`` with nothing in flight. Once the
        snapshot exists it is the sandbox: a kill that fails leaves the source
        as an orphan, killed later, rather than discarding the only copy.
        """
        if state.snapshot_id is not None:
            return True
        loop = asyncio.get_running_loop()
        sandbox = self._sandbox(handle)
        live_id = self._live_id(handle)
        started = loop.time()
        try:
            snapshot_id = await self._snapshot_sandbox(handle, sandbox, None)
        except BaseException:
            # The capture may have left the sandbox paused: the next request reconnects.
            state.parked = True
            raise
        snapped = loop.time()
        state.snapshot_id = snapshot_id
        state.parked = True
        state.parked_at = snapped
        state.suspends += 1
        # The snapshot holds the sandbox now; its lease would only renew a sandbox being killed.
        self._leases.pop(live_id, None)
        try:
            await self._stop(sandbox, live_id)
        except BaseException as exc:
            state.orphans.append(sandbox)
            LOGGER.warning(
                "e2b: suspended %s to snapshot %s but could not kill %s: %s",
                handle.sandbox_id,
                snapshot_id,
                live_id,
                exc,
            )
            if isinstance(exc, Exception):
                return True
            raise
        done = loop.time()
        state.suspend_s += done - started
        LOGGER.debug(
            "e2b: suspended %s (%s) to snapshot %s in %.2fs (snapshot %.2fs, kill %.2fs)",
            handle.sandbox_id,
            reason,
            snapshot_id,
            done - started,
            snapped - started,
            done - snapped,
        )
        return True

    async def _restore_locked(self, handle: SandboxHandle, state: _E2BSandboxState, *, reason: str) -> None:
        """Create a sandbox from the snapshot, take it over, then delete the snapshot.

        The sandbox is created by :meth:`create_from_snapshot` from the spec
        create() was given, so it gets its lifetime, lease, network rules and
        metadata again. The caller holds ``state.lock``. A failed restore keeps
        the snapshot, so the next request tries again.
        """
        loop = asyncio.get_running_loop()
        snapshot_id = state.snapshot_id
        assert snapshot_id is not None and state.spec is not None
        started = loop.time()
        # Not retried: creating a sandbox is not idempotent.
        restored = await self._create_detached(handle, snapshot_id, state.spec)
        elapsed = loop.time() - started
        parked_for = loop.time() - state.parked_at if state.parked_at is not None else 0.0
        handle.raw = restored.raw
        state.snapshot_id = None
        state.parked = False
        state.parked_at = None
        state.restores += 1
        state.restore_s += elapsed
        LOGGER.debug(
            "e2b: restored %s (%s) as %s from snapshot %s in %.2fs after %.1fs suspended",
            handle.sandbox_id,
            reason,
            restored.sandbox_id,
            snapshot_id,
            elapsed,
            parked_for,
        )
        # Only now: until the new sandbox existed the snapshot was the only copy.
        # A delete that fails is retried after the next restore and at close.
        state.stale_snapshots.append(snapshot_id)
        await self._delete_stale_snapshots(state)
        await self._kill_orphans(state)

    async def _create_detached(self, handle: SandboxHandle, snapshot_id: str, spec: SandboxSpec) -> SandboxHandle:
        """Restore in a task of its own, so a cancelled caller leaves the new sandbox to be killed, not leaked."""
        task = asyncio.get_running_loop().create_task(self.create_from_snapshot(snapshot_id, spec))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self._run_cleanup(
                self._reap(task), f"e2b-abandoned-restore-cleanup:{handle.sandbox_id}", self._abandoned_creates
            )
            raise

    async def _reap(self, task: asyncio.Task[SandboxHandle]) -> None:
        try:
            restored = await task
        except Exception:  # noqa: BLE001 - nothing was created
            return
        await self._cleanup_failed_create(restored.raw, "restore cancelled")

    async def _delete_snapshot(self, snapshot_id: str) -> bool:
        """Delete a snapshot, best effort; a failure is logged with its ID."""
        try:
            await self.delete_snapshot(snapshot_id)
        except Exception as exc:  # noqa: BLE001 - cleanup must not fail the request
            LOGGER.warning("e2b: could not delete snapshot %s: %s", snapshot_id, exc)
            return False
        return True

    async def _delete_stale_snapshots(self, state: _E2BSandboxState) -> bool:
        """Delete the snapshots no sandbox needs any more; returns whether none is left."""
        for snapshot_id in list(state.stale_snapshots):
            if await self._delete_snapshot(snapshot_id):
                state.stale_snapshots.remove(snapshot_id)
        return not state.stale_snapshots

    async def _kill_orphans(self, state: _E2BSandboxState) -> None:
        for sandbox in list(state.orphans):
            try:
                await self._stop(sandbox, str(sandbox.sandbox_id))
            except Exception as exc:  # noqa: BLE001 - retried at the next restore or close
                LOGGER.warning("e2b: %s still not killed: %s", sandbox.sandbox_id, exc)
                continue
            state.orphans.remove(sandbox)

    # ------------------------------------------------------------- snapshots

    async def snapshot(self, handle: SandboxHandle, *, name: str | None = None) -> str:
        """Snapshot the whole VM and return the snapshot id; it is usable when this returns.

        The VM pauses for the moment it is captured and then keeps running. Not retried: a repeated request could
        leave a second snapshot nobody knows the id of. ``name`` is sent only with ``snapshots.send_names``. A
        request that sent one and ends without an id, cancelled or failed, has that name deleted off the caller's
        path: the service may have taken the snapshot all the same. So a name is used for one request only. A
        request the service refused (``_is_refused``) took no snapshot, so its name is left alone: a name that is
        already taken is refused, and deleting it would delete the snapshot that holds it.

        Under an idle policy this is a request like a command: a parked sandbox is brought back first.
        """
        self._sandbox(handle)
        completed = False
        try:
            async with self._in_flight(handle) as sandbox:
                snapshot_id = await self._snapshot_sandbox(handle, sandbox, name)
            completed = True
        finally:
            await self._after_request(handle, wait=completed)
        return snapshot_id

    async def _snapshot_sandbox(self, handle: SandboxHandle, sandbox: Any, name: str | None) -> str:
        """Snapshot ``sandbox``, the SDK object of ``handle``; see :meth:`snapshot`."""
        create_snapshot = getattr(sandbox, "create_snapshot", None)
        if create_snapshot is None:
            raise E2BSnapshotError(
                "The installed e2b SDK has no AsyncSandbox.create_snapshot; install a release that has it "
                f"within '{E2B_SDK_CONSTRAINT}'"
            )
        sent_name = name if self._snapshots.send_names else None
        snapshot_id = None
        refused = False
        try:
            info = await create_snapshot(sent_name, **self._request_params())
            snapshot_id = getattr(info, "snapshot_id", None)
        except Exception as error:
            refused = _is_refused(error)
            live_id = self._live_id(handle)
            if not self._in_grace(live_id) and await self._gone_behind_unparsed_reply(error, live_id):
                raise E2BSnapshotError(
                    f"e2b sandbox {handle.sandbox_id!r} is gone and cannot be snapshotted (HTTP 404)"
                ) from error
            raise
        finally:
            if sent_name is not None and not snapshot_id and not refused:
                self._run_cleanup(
                    self._delete_unreturned_snapshot(sent_name),
                    f"e2b-unreturned-snapshot:{sent_name}",
                    self._unreturned_snapshots,
                )
        if not snapshot_id:
            raise E2BSnapshotError(f"e2b create_snapshot returned no snapshot id for sandbox {handle.sandbox_id!r}")
        return str(snapshot_id)

    async def _delete_unreturned_snapshot(self, name: str) -> None:
        """Delete by name a snapshot whose request returned no id; the service may have taken it all the same."""
        try:
            await self.delete_snapshot(name)
        except Exception as error:  # noqa: BLE001 - nothing awaits this; the name still finds the snapshot later
            LOGGER.warning("could not delete e2b snapshot %r, whose request returned no id: %r", name, error)

    async def wait_snapshot_ready(self, snapshot_id: str) -> None:
        """Nothing to wait for: an E2B snapshot is usable once ``snapshot`` returns."""
        return None

    async def delete_snapshot(self, snapshot_id: str) -> None:
        """Delete a snapshot (its template), by id or by name; one that is already gone is not an error."""
        e2b = _require_e2b_sdk()
        try:
            await self._with_retries(
                lambda: e2b.AsyncSandbox.delete_snapshot(snapshot_id, **self._api_params()),
                operation="delete_snapshot",
            )
        except Exception as error:
            # The lookup takes the template's id or name without its tag.
            if _is_not_found(error, e2b) or await self._gone_behind_unparsed_reply(
                error, snapshot_id, path=f"/templates/{snapshot_id.split(':', 1)[0]}"
            ):
                return
            raise SandboxSnapshotError(
                f"E2B could not delete snapshot {snapshot_id!r}: {error}", snapshot_id=snapshot_id
            ) from error

    async def list_snapshots(self, prefix: str) -> list[SandboxSnapshotInfo]:
        """Every snapshot one of whose names starts with ``prefix``; the service matches whole names only.

        A snapshot's name is its template alias without the team namespace and tag. One taken without a name has
        ``name=None`` and matches only the empty prefix. Without ``snapshots.list_by_name`` a non-empty prefix finds
        none and the service is not asked. Raises ``SandboxSnapshotError`` when the listing fails, or is not complete
        within ``operations.snapshot_list_timeout_s``.
        """
        if prefix and not self._snapshots.list_by_name:
            return []
        e2b = _require_e2b_sdk()
        found: list[SandboxSnapshotInfo] = []
        budget_s = self._operations.snapshot_list_timeout_s
        budget = asyncio.timeout(budget_s)
        try:
            async with budget:
                paginator = e2b.AsyncSandbox.list_snapshots(**self._api_params())
                while paginator.has_next:
                    for info in await paginator.next_items():
                        names = [
                            str(full_name).rsplit("/", 1)[-1].split(":", 1)[0]
                            for full_name in getattr(info, "names", None) or []
                        ]
                        name = next((name for name in names if name.startswith(prefix)), None)
                        if name is not None or (not prefix and not names):
                            found.append(SandboxSnapshotInfo(snapshot_id=str(info.snapshot_id), name=name))
        except TimeoutError as error:
            if not budget.expired():
                raise SandboxSnapshotError(f"E2B snapshot listing failed: {error}") from error
            raise SandboxSnapshotError(f"E2B snapshot listing did not finish within {budget_s:g}s") from error
        except Exception as error:
            raise SandboxSnapshotError(f"E2B snapshot listing failed: {error}") from error
        return found

    # -------------------------------------------------------------- commands

    async def _run_background(self, sandbox: Any, kwargs: dict[str, Any]) -> Any:
        """Run a command detached, reattaching by pid if the stream drops.

        ``commands.run(background=True)`` returns as soon as the process has
        started, handing back its pid. The command then keeps running inside
        the sandbox independently of the stream carrying its output, so losing
        that stream -- a gateway rollout, a proxy restart, a network blip --
        no longer destroys the command: reattach with ``commands.connect(pid)``
        and the real exit code still arrives.

        Reattaching has two inherent limits:

        * **Output emitted while disconnected is lost.** Output already
          received by the previous handle is retained and combined with the
          reattached stream, but the stream is live rather than replayed.
        * **The process must still be running.** ``connect`` raises
          not-found once it has exited, so a command that finishes during the
          gap cannot be recovered.
        """
        e2b = _require_e2b_sdk()
        command_timeout = kwargs.get("timeout")
        started = monotonic()
        deadline = (
            started + float(command_timeout) if command_timeout is not None and float(command_timeout) > 0 else None
        )
        handle = await sandbox.commands.run(**kwargs, background=True)
        pid = getattr(handle, "pid", None)
        stdout = ""
        stderr = ""

        # Never swallowed while reattaching: a non-zero exit is a real outcome, and so is a timeout at the command's
        # own deadline. A timeout before it is the stream's (E2B reports a dropped stream as a TimeoutException, and
        # its "could not be reached" is one too), so the command is reattached like after any transport failure.
        exit_exc = getattr(e2b, "CommandExitException", None)
        timeout_exc = getattr(e2b, "TimeoutException", None)

        def at_deadline(exc: BaseException) -> bool:
            timed_out = isinstance(exc, TimeoutError) or (
                isinstance(timeout_exc, type) and isinstance(exc, timeout_exc)
            )
            return (
                timed_out
                and deadline is not None
                and monotonic() - started >= _DEADLINE_FRACTION * float(command_timeout)
            )

        for attempt in range(self._exec.reconnect_attempts + 1):
            try:
                result = await handle.wait()
                result.stdout = stdout + (getattr(result, "stdout", "") or "")
                result.stderr = stderr + (getattr(result, "stderr", "") or "")
                return result
            except Exception as exc:  # noqa: BLE001 - transport failure unless an exit or the deadline; reattach
                if isinstance(exit_exc, type) and isinstance(exc, exit_exc):
                    exc.stdout = stdout + (getattr(exc, "stdout", "") or "")
                    exc.stderr = stderr + (getattr(exc, "stderr", "") or "")
                    raise
                if at_deadline(exc):
                    raise
                stdout += getattr(handle, "stdout", "") or ""
                stderr += getattr(handle, "stderr", "") or ""
                if pid is None or attempt >= self._exec.reconnect_attempts:
                    raise
                LOGGER.warning(
                    "e2b command stream lost (pid=%s, attempt %d/%d): %s; reattaching",
                    pid,
                    attempt + 1,
                    self._exec.reconnect_attempts,
                    exc,
                )
                reconnect_timeout = command_timeout
                reconnect_request_timeout = kwargs.get("request_timeout")
                if deadline is not None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"e2b command timed out after {command_timeout}s") from exc
                    reconnect_timeout = remaining
                    if reconnect_request_timeout in (None, 0):
                        reconnect_request_timeout = remaining
                    else:
                        reconnect_request_timeout = min(float(reconnect_request_timeout), remaining)
                try:
                    handle = await sandbox.commands.connect(
                        pid,
                        timeout=reconnect_timeout,
                        request_timeout=reconnect_request_timeout,
                    )
                except Exception as reconnect_exc:
                    # Typically not-found: the command finished while we were
                    # disconnected, so its result is gone. Report the original
                    # transport failure, which explains what actually happened.
                    raise exc from reconnect_exc
        raise AssertionError("unreachable")  # pragma: no cover

    async def exec(
        self,
        handle: SandboxHandle,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        command = require_shell_text(command, provider=self.name)
        self._sandbox(handle)

        effective_timeout = timeout_s if timeout_s is not None else self._exec.default_timeout_s
        if effective_timeout is not None and (not _is_finite_number(effective_timeout) or effective_timeout < 0):
            raise ValueError("e2b command timeout_s must be >= 0")
        effective_user = user if user is not None else self._exec.user
        kwargs: dict[str, Any] = {"cmd": command}
        if cwd is not None:
            kwargs["cwd"] = cwd
        exec_id = uuid.uuid4().hex
        kwargs["envs"] = {**{str(k): str(v) for k, v in (env or {}).items()}, _EXEC_MARKER_ENV: exec_id}
        if effective_user is not None:
            kwargs["user"] = str(effective_user)
        # E2B treats ``timeout`` as "no timeout" when falsy; keep None explicit.
        kwargs["timeout"] = float(effective_timeout) if effective_timeout is not None else None
        kwargs["request_timeout"] = self._exec_request_timeout()

        completed = False
        try:
            result = await self._run_command(handle, kwargs, effective_timeout, exec_id)
            completed = True
        except E2BResumeError as exc:
            return SandboxExecResult(
                stdout=None, stderr=str(exc), return_code=SANDBOX_RUNTIME_RETURN_CODE, error_type="sandbox"
            )
        finally:
            await self._after_request(handle, wait=completed)
        return result

    async def _run_command(
        self, handle: SandboxHandle, kwargs: dict[str, Any], effective_timeout: float | None, exec_id: str
    ) -> SandboxExecResult:
        e2b = _require_e2b_sdk()
        timeout_exc = getattr(e2b, "TimeoutException", None)
        # E2B 2.62+; a TimeoutException subclass, so check it first.
        not_running_exc = getattr(e2b, "SandboxNotRunningException", None)
        exit_exc = getattr(e2b, "CommandExitException", None)
        async with self._in_flight(handle) as sandbox:
            started = monotonic()
            try:
                if self._exec.background:
                    result = await self._run_background(sandbox, kwargs)
                else:
                    result = await sandbox.commands.run(**kwargs)
            except Exception as exc:
                # A non-zero exit is a normal outcome, not a provider failure.
                if isinstance(exit_exc, type) and isinstance(exc, exit_exc):
                    return SandboxExecResult(
                        stdout=getattr(exc, "stdout", None),
                        stderr=getattr(exc, "stderr", None),
                        return_code=int(getattr(exc, "exit_code", 1) or 1),
                    )
                # The sandbox was killed, paused or reached its lifetime (ttl_s): the
                # command has no exit code and retrying on this sandbox cannot help.
                if isinstance(not_running_exc, type) and isinstance(exc, not_running_exc):
                    return SandboxExecResult(
                        stdout=None,
                        stderr=f"e2b sandbox is not running: {exc}",
                        return_code=SANDBOX_RUNTIME_RETURN_CODE,
                        error_type="sandbox",
                    )
                if _is_unreachable(exc, e2b):
                    raise E2BSandboxUnreachableError(
                        f"the e2b gateway could not reach sandbox {handle.sandbox_id}: {exc}"
                    ) from exc
                # E2B uses one TimeoutException for stream-open timeouts, the
                # running stream deadline, sandbox expiry and server cancellation.
                # A timeout at the configured deadline is the command's own, and is
                # reported like every provider's: exit 124, error_type "timeout".
                # Any earlier one keeps the SDK detail.
                timed_out = isinstance(exc, TimeoutError) or (
                    isinstance(timeout_exc, type) and isinstance(exc, timeout_exc)
                )
                if timed_out and effective_timeout and monotonic() - started >= _DEADLINE_FRACTION * effective_timeout:
                    # Still inside the request, so an idle park cannot cut the kill off.
                    await self._kill_marked(sandbox, f"{_EXEC_MARKER_ENV}={exec_id}")
                    return SandboxExecResult(
                        stdout=None,
                        stderr=f"Command timed out after {effective_timeout:g}s",
                        return_code=_TIMEOUT_RETURN_CODE,
                        error_type="timeout",
                    )
                if timed_out:
                    raise TimeoutError(
                        f"e2b command did not complete: {exc} (configured wait/stream budget={effective_timeout}s)"
                    ) from exc
                raise

        return SandboxExecResult(
            stdout=getattr(result, "stdout", None),
            stderr=getattr(result, "stderr", None),
            return_code=int(getattr(result, "exit_code", 0) or 0),
        )

    async def _kill_marked(self, sandbox: Any, marker: str) -> None:
        """Kill what a timed-out command left running, found by its environment marker; best effort."""
        script = _KILL_MARKED_SCRIPT.format(marker=shlex.quote(marker))
        try:
            await sandbox.commands.run(
                cmd=f"bash -c {shlex.quote(script)}",
                user="root",
                timeout=_KILL_MARKED_TIMEOUT_S,
                request_timeout=self._exec_request_timeout(),
            )
        except Exception as error:  # noqa: BLE001 - the timeout is reported either way
            LOGGER.warning("could not end the processes a timed-out e2b command left running: %r", error)

    # ----------------------------------------------------------------- files

    async def write_file(self, handle: SandboxHandle, target_path: str, data: str | bytes) -> None:
        self._sandbox(handle)
        completed = False
        try:
            async with self._in_flight(handle) as sandbox:
                await self._with_retries(
                    lambda: sandbox.files.write(target_path, data, **self._request_params()),
                    operation="write_file",
                )
            completed = True
        finally:
            await self._after_request(handle, wait=completed)

    async def read_file(self, handle: SandboxHandle, source_path: str) -> bytes:
        self._sandbox(handle)
        completed = False
        try:
            async with self._in_flight(handle) as sandbox:
                data = await self._with_retries(
                    lambda: sandbox.files.read(source_path, format="bytes", **self._request_params()),
                    operation="read_file",
                )
            completed = True
        finally:
            await self._after_request(handle, wait=completed)
        return data if isinstance(data, bytes) else bytes(data)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        source = Path(source_path)
        if not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        await self.write_file(handle, target_path, source.read_bytes())

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(await self.read_file(handle, source_path))
