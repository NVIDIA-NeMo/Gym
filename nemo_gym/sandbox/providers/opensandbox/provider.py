# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenSandbox provider implementation."""

import asyncio
import copy
import functools
import hashlib
import importlib.metadata
import ipaddress
import logging
import math
import os
import random
import re
import shlex
import ssl
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable, ClassVar, Literal, NoReturn
from urllib.parse import quote, urlsplit

from packaging.requirements import Requirement
from pydantic import Field, model_validator

from nemo_gym.core.failure_kinds import (
    PROVIDER_COMMAND_OUTCOME_UNKNOWN,
    PROVIDER_COMMAND_TIMEOUT,
    PROVIDER_CREATE_PENDING,
    PROVIDER_CREATE_TIMEOUT,
    PROVIDER_CREATE_UNRECORDED,
    PROVIDER_INTERNAL_ERROR,
    PROVIDER_IO_TIMEOUT,
    PROVIDER_NOT_READY,
    PROVIDER_OOM_KILLED,
    PROVIDER_PROTOCOL_ERROR,
    PROVIDER_PTY_BUSY,
    PROVIDER_PTY_UNAVAILABLE,
    PROVIDER_REQUEST_FAILED,
    PROVIDER_SETUP_FAILED,
    PROVIDER_STATUS_UNAVAILABLE,
    PROVIDER_UNAVAILABLE,
    FailureClassificationConfig,
)
from nemo_gym.core.failure_records import SandboxFailureDetails
from nemo_gym.core.failure_transport import observe_failure
from nemo_gym.core.outcome_policy import OutcomeAction, OutcomePolicyConfig, failure_outcome_policy
from nemo_gym.core.typed_exceptions import NgFailureEvent

# Re-exported names keep their old import path (see tests/unit_tests/fixtures/import_surface.json).
from nemo_gym.sandbox.attribution import (  # noqa: F401
    ATTRIBUTION_KEY_PREFIX_RE,
    DEFAULT_ATTRIBUTION_KEY_PREFIX,
    METADATA_VALUE_RE,
    RUN_KEY,
    AttributionConfig,
    log_attribution_once,
    resolve_attribution,
    resolve_run_id,
    sanitize_label_value,
)
from nemo_gym.sandbox.providers.base import (
    NETWORK_RULES,
    ORPHAN_REAP_TIMEOUT_S,
    PLACEMENT_GROUP_KEY,
    NetworkRule,
    SandboxCapabilities,
    SandboxEndpoint,
    SandboxExecArgvUnsupportedError,
    SandboxExecResult,
    SandboxHandle,
    SandboxProviderOptionTypeError,
    SandboxPtySession,
    SandboxPtySpec,
    SandboxResources,
    SandboxSidecarSpec,
    SandboxSnapshotError,
    SandboxSnapshotFailedError,
    SandboxSnapshotInfo,
    SandboxSnapshotInUseError,
    SandboxSnapshotNotFoundError,
    SandboxSpec,
    SandboxStatus,
    clamp_resource_requests,
)
from nemo_gym.sandbox.providers.opensandbox.failures import names_command, opensandbox_failure
from nemo_gym.sandbox.providers.utils import coerce_config as _coerce_config
from nemo_gym.sandbox.resource_telemetry import ResourceAllocation
from nemo_gym.sandbox.utils import rewrite_image
from nemo_gym.telemetry._fallbacks import is_span_group_enabled
from nemo_gym.telemetry.gym_metrics import record_sandbox_create_retry
from nemo_gym.telemetry.setup import is_metrics_exporter_active
from nemo_gym.telemetry.span_groups import GymSpanGroup
from nemo_gym.utils.exception_inspection import bounded_text, error_to_http_status, explicit_causes
from nemo_gym.utils.network_policy import allowlist_policy, check_default_network, default_network_hosts


LOGGER = logging.getLogger(__name__)
logging.getLogger("opensandbox").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)


# Management API listing page size, the largest the server accepts: the listing has no prefix filter, so every
# page of the store is read, and fewer pages are fewer requests and fewer chances for a concurrent change to
# shift an item between two of them.
SNAPSHOT_LIST_PAGE_SIZE = 200
# The process that keeps a sandbox running when its spec names no entrypoint. The SDK's own default is
# ``tail -f /dev/null``: OpenSandbox's bootstrap (PID 1) waits on that process and exits with its status, so a
# task command that matches it (``pkill -9 -f tail``) ends the whole container with exit code 137. This loop
# has no ``tail`` in its command line, and killing its ``sleep`` child only restarts it.
DEFAULT_KEEPALIVE_ENTRYPOINT = ("sh", "-c", "while :; do sleep 2147483647; done")
# The management API's error code for a snapshot it does not have.
SNAPSHOT_NOT_FOUND_CODE = "SNAPSHOT::NOT_FOUND"
# How much of a management API error body is kept in an error message.
MANAGEMENT_ERROR_BODY_CHARS = 500


@dataclass(eq=False)
class _BackgroundCommandPoll:
    """One background command's poll loop, woken when a checkpoint polling scope of its sandbox opens or closes."""

    wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    # Set when a parked scope opens for the sandbox, cleared before each status request: a request that fails
    # with this set overlapped a checkpoint, while the sandbox may not answer.
    parked: bool = False


class _MissingSandboxTerminateFilter(logging.Filter):
    """Hide the SDK warning emitted when terminate reaches its desired state."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not (
            record.levelno == logging.WARNING
            and message.startswith("Failed to terminate sandbox ")
            and "[KUBERNETES::SANDBOX_NOT_FOUND]" in message
        )


logging.getLogger("opensandbox.adapters.sandboxes_adapter").addFilter(_MissingSandboxTerminateFilter())


@dataclass(frozen=True)
class _SandboxDeathNotice:
    message: str
    failure_kind: str
    provider_status_reason: str | None = None


@dataclass
class _LifecycleAnswers:
    """What the lifecycle API said about a sandbox that a command lost, also when it proves no cause."""

    state: str | None = None
    answered_at: float = 0.0
    # Why the latest request has no answer. None once a request succeeds.
    error: str | None = None
    reason: str | None = None
    message: str | None = None
    container_exit_code: int | None = None

    def answered(self, status: Any, *, now: float) -> None:
        state, reason, message = (getattr(status, name, None) for name in ("state", "reason", "message"))
        self.state = str(getattr(state, "value", state))[:256] if state is not None else None
        self.answered_at, self.error = now, None
        self.reason = bounded_text(reason, 2000) if isinstance(reason, str) and reason else None
        self.message = bounded_text(message, 2000) if isinstance(message, str) and message else None
        # The controller's report of a single failed pod names the container that exited. A sidecar's is not ours.
        exited = re.match(
            rf"1/1 observed pods failed; .* container {_USER_CONTAINER} exited with code (\d{{1,3}}) \(",
            self.message or "",
        )
        if exited:
            self.container_exit_code = int(exited[1])

    def failed(self, error: BaseException) -> None:
        """Keep the type and HTTP status only: the message of an SDK error can contain request data."""
        status = error_to_http_status(error)
        self.error = type(error).__name__[:200] + (f" (HTTP {status})" if status is not None else "")

    def details(self, *, now: float) -> dict[str, Any]:
        return {
            "provider_state": self.state,
            "provider_state_age_s": round(max(0.0, now - self.answered_at)) if self.state is not None else None,
            "provider_state_error": self.error,
            "provider_status_reason": self.reason,
            "provider_status_message": self.message,
            "container_exit_code": self.container_exit_code,
        }

    def add_to(self, failure: NgFailureEvent, *, now: float) -> None:
        """Complete the details of a failure built before the lifecycle API answered. Nothing else of it changes."""
        known = {key: value for key, value in self.details(now=now).items() if value is not None}
        if known and isinstance(failure.details, SandboxFailureDetails):
            missing = {key: value for key, value in known.items() if getattr(failure.details, key) is None}
            failure.details = failure.details.model_copy(update=missing)


# The single-pod template names its user container sandbox and its pod <sandbox-id>-0.
# Pool allocations and aggregate multi-pod failures need a separate identity contract.
_USER_CONTAINER = "sandbox"
_LIFECYCLE_SINGLE_POD_SUFFIX = "-0"
# A cell router in front of several servers adds its cell to each sandbox ID, as in c5-<server ID>. The server behind
# it names the pod after its own ID, which is a UUID. One token and one dash before a whole UUID keep the split
# unambiguous, so an ID without a cell is read as before.
_CELL_ROUTED_SANDBOX_ID = re.compile(
    r"[A-Za-z0-9]+-(?P<server_id>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
)


def _lifecycle_oom_evidence(info: Any, *, sandbox_id: str) -> _SandboxDeathNotice | None:
    """Read the known controller's persisted current-container report from the control plane.

    Command-status 410 bodies can come from the sandbox's exec daemon, even through
    the server proxy. Only GET /sandboxes/{id} supplies this lifecycle evidence.
    Unknown layouts, mismatched identities and ambiguous container reports fail closed.
    """
    status = getattr(info, "status", None)
    if (
        getattr(info, "id", None) != sandbox_id
        or getattr(status, "state", None) != "Failed"
        or getattr(status, "reason", None) != "FAILED"
    ):
        return None
    report = getattr(status, "message", None)
    if not isinstance(report, str) or len(report) > 65536:
        return None
    pod_owners = [sandbox_id]
    if routed := _CELL_ROUTED_SANDBOX_ID.fullmatch(sandbox_id):
        # The info.id check above already ties this report to the routed ID.
        pod_owners.append(routed["server_id"])
    pod = "|".join(re.escape(f"{owner}{_LIFECYCLE_SINGLE_POD_SUFFIX}") for owner in pod_owners)
    container = re.escape(_USER_CONTAINER)
    match = re.fullmatch(
        rf"1/1 observed pods failed; primary reason=ContainerFailed; sample pod=(?P<pod>{pod}); "
        rf"sample detail=Pod (?P=pod) container {container} exited with code (?P<exit>\d{{1,3}}) \(OOMKilled\)",
        report,
    )
    if match is None or not 1 <= int(match["exit"]) <= 255:
        return None
    return _SandboxDeathNotice(
        f"Sandbox was OOM-killed; lifecycle status confirms {report}",
        failure_kind=PROVIDER_OOM_KILLED,
        provider_status_reason=status.reason,
    )


# The lifecycle report of a sandbox whose container exited by itself, as a failed create quotes it.
_CONTAINER_EXITED = re.compile(
    r"primary reason=ContainerFailed; .* exited with code (?P<exit>\d{1,3}) \((?!OOMKilled)"
)

# execd reports os/exec launch errors through CommandExecError, before a child runs.
# Older servers omit the credential hint; both shapes must retain the fork/exec prefix.
# https://github.com/opensandbox-group/OpenSandbox/blob/c9df3df530464b9ae2a7580856f6b9bd52b507cc/components/execd/pkg/runtime/command.go#L265-L277
_ROOT_LAUNCH_REFUSAL = re.compile(r"fork/exec [^\r\n]+: operation not permitted(?: \(switching to uid=0\b[^\r\n]*\))?")

# execd's messages for the program of an argument list that it cannot start. It looks a bare name up on PATH itself
# and starts a path through os/exec, whose error names the path and the reason. The program is not found (a shell's
# exit status 127), or it is found and cannot be executed (126); execd adds its credential hint to a permission error
# when it switches the user. Any other reason, such as a process that could not be created, is not the program's.
_PROGRAM_NOT_FOUND = re.compile(
    r'exec: "[^\r\n]+": executable file not found in \$PATH'
    r"|fork/exec [^\r\n]+: (?:no such file or directory|not a directory)"
)
_PROGRAM_NOT_EXECUTABLE = re.compile(
    r"fork/exec [^\r\n]+: (?:permission denied(?: \(switching to uid=[^\r\n]*\))?|exec format error)"
)


def _inspect_oom_evidence(inspect: str) -> str | None:
    """Read only the current user container state from OpenSandbox inspect text."""
    lines = inspect.splitlines()
    if sum(line == "Containers:" for line in lines) == 1:
        in_containers = False
        container: str | None = None
        sandbox_count = 0
        sandbox_states: list[str] = []
        for line in lines:
            if line == "Containers:":
                in_containers = True
                container = None
            elif in_containers and line and not line.startswith(" "):
                in_containers = False
            elif in_containers:
                header = re.fullmatch(r"  ([^:\s]+):", line)
                if header is not None:
                    container = header.group(1)
                    if container == _USER_CONTAINER:
                        sandbox_count += 1
                elif container == _USER_CONTAINER and (state := re.fullmatch(r"    State:\s+(.+)", line)):
                    sandbox_states.append(state.group(1))
        if (
            sandbox_count == 1
            and len(sandbox_states) == 1
            and re.fullmatch(r"Terminated \(exit=\d+, reason=OOMKilled\)", sandbox_states[0]) is not None
        ):
            return f"sandbox State: {sandbox_states[0]}"
        return None

    # Docker inspect describes one sandbox container, not a Pod with sidecars.
    oom_lines = [line for line in lines if line.startswith("OOMKilled:")]
    running_lines = [line for line in lines if line.startswith("Running:")]
    if (
        not any(line == "Containers:" for line in lines)
        and sum(line.startswith("Container ID:") for line in lines) == 1
        and len(running_lines) == 1
        and re.fullmatch(r"Running:\s+False", running_lines[0]) is not None
        and len(oom_lines) == 1
        and re.fullmatch(r"OOMKilled:\s+True", oom_lines[0]) is not None
    ):
        return "Docker OOMKilled: True"
    return None


# Kubernetes prefixed-key namespace for auto-injected attribution labels (team/user/workload/run).
# Per-attempt metadata key (under the attribution prefix): the only handle on a sandbox whose create
# request never returned, so a timed-out attempt can find and delete what it started.
CREATE_ATTEMPT_KEY = "create-attempt"
# Metadata key (under the attribution prefix) that marks a sidecar's sandbox with the sidecar's name, so cleanup and
# dashboards can tell it from a task sandbox.
SIDECAR_KEY = "sidecar"
# The ports of a sandbox's exec daemon and egress API. A sidecar never offers them to its main sandbox.
CONTROL_PORTS = frozenset({44772, 18080})
# The management API's error code when nothing listens on the sandbox port a request is proxied to.
BACKEND_CONNECTION_FAILED_CODE = "BACKEND_CONNECTION_FAILED"
# How often a sidecar's service ports are asked again while its service starts.
SIDECAR_PORT_POLL_INTERVAL_S = 1.0
# How much of a sidecar service's answer the readiness wait reads.
SIDECAR_ANSWER_READ_BYTES = 4096
# How long a sidecar's service may take to listen when the spec names no ``ready_timeout_s``.
DEFAULT_SIDECAR_READY_TIMEOUT_S = 120.0
PENDING_SANDBOX_STATES = {"PENDING"}
# The limits the OpenSandbox SDK sends when a create declares none; requests are clamped against them too.
SDK_DEFAULT_RESOURCE_LIMITS = SandboxResources.from_mapping({"cpu": 1, "memory_mib": 2048})
# The SDK's own request timeout when the provider passes none (its ``ConnectionConfig`` default).
SDK_DEFAULT_REQUEST_TIMEOUT_S = 30.0
# How long before its request timeout a create still open is looked up by its attempt key (at most half that timeout).
# A service that gives up on a sandbox deletes it before it answers, so a lookup only after the timeout can miss it.
OPEN_CREATE_LOOKUP_LEAD_S = 30.0
# Added to the request bound plus the readiness wait when ``create.timeout_s`` is not configured: room for
# the two endpoint lookups between the create request and the health check.
CREATE_BUDGET_SLACK_S = 30.0
# Create budgets already warned about, per process: servers build a provider per sandbox, so an instance
# attribute would repeat the warning on every create of a configuration that is below the sum.
_BUDGET_WARNINGS: set[tuple[float, float, float]] = set()
# Timed-out create requests the service held no sandbox for, shortly before their timeout or after it, since it last
# recorded one, per deployment. Per process for the same reason: each sandbox has a provider of its own.
_UNRECORDED_CREATES: dict[tuple[str, str], int] = {}
# Kubernetes label-key prefixes must be DNS-1123 subdomains (max 253 chars).
# Returned as stderr when a finished background command's output file was deleted,
# so a caller that needed the output sees why it is empty.
DELETED_OUTPUT_NOTE = (
    "OpenSandbox could not return this command's output: the output file was deleted, for example "
    "by a command that cleaned the temporary directory. The command's exit status is kept."
)
DEFAULT_IMAGE_PULL_POLICY = "IfNotPresent"
DEFAULT_NETWORK_POLICY: dict[str, Any] = {"defaultAction": "deny", "egress": []}
IMAGE_PULL_POLICY_EXTENSION_KEY = "imagePullPolicy"
IMAGE_PULL_POLICY_ANNOTATION_EXTENSION_KEY = "opensandbox.extensions.image-pull-policy"
VALID_IMAGE_PULL_POLICIES = {"Always", "IfNotPresent", "Never"}
STATUS_CODE_RE = re.compile(r"(?:status code|http)\D+(\d{3})", re.IGNORECASE)


def validate_image_pull_policy(image_pull_policy: str) -> str:
    """Validate a Kubernetes-compatible container image pull policy."""
    if image_pull_policy not in VALID_IMAGE_PULL_POLICIES:
        allowed = ", ".join(sorted(VALID_IMAGE_PULL_POLICIES))
        raise ValueError(f"image_pull_policy must be one of: {allowed}")
    return image_pull_policy


def _require_opensandbox_sdk() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from opensandbox import Sandbox
        from opensandbox.config import ConnectionConfig
        from opensandbox.models.execd import RunCommandOpts
        from opensandbox.models.sandboxes import PlatformSpec, Volume
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "OpenSandbox SDK is required for the opensandbox sandbox provider. "
            "Install nemo-gym[sandbox] in the runtime image before using "
            "env.sandbox.provider.name=opensandbox."
        ) from e

    return Sandbox, ConnectionConfig, RunCommandOpts, PlatformSpec, Volume


# The first SDK whose ``commands.run`` takes an argument list, which it sends as execd's ``argv`` instead of shell text.
ARGV_SDK_REQUIREMENT = "opensandbox>=1.1.0"


@functools.cache
def _sdk_sends_argv() -> bool:
    """Whether the installed SDK meets ``ARGV_SDK_REQUIREMENT``; Gym's own lower bound predates it.

    Logs the requirement once when it does not: ``AsyncSandbox.exec`` then refuses an argument list without
    naming the SDK.
    """
    try:
        installed = importlib.metadata.version("opensandbox")
    except importlib.metadata.PackageNotFoundError:
        return False
    sends_argv = Requirement(ARGV_SDK_REQUIREMENT).specifier.contains(installed, prereleases=True)
    if not sends_argv:
        LOGGER.warning(
            "The installed opensandbox %s cannot send an exec argument list; running one without a shell needs %s",
            installed,
            ARGV_SDK_REQUIREMENT,
        )
    return sends_argv


def _require_opensandbox_lifecycle_sdk() -> tuple[Any, Any]:
    """The SDK's management-API pieces that work without a sandbox handle: list and delete."""
    from opensandbox.adapters.factory import AdapterFactory
    from opensandbox.models.sandboxes import SandboxFilter

    return AdapterFactory, SandboxFilter


def _require_tenacity() -> tuple[Any, Any, Any, Any]:
    try:
        from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_random_exponential
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "tenacity is required for OpenSandbox retry handling. Install nemo-gym[sandbox] before using "
            "env.sandbox.provider.name=opensandbox."
        ) from e

    return AsyncRetrying, retry_if_exception, stop_after_attempt, wait_random_exponential


def _exception_status_code(exception: BaseException) -> int | None:
    status = error_to_http_status(exception)
    if status is not None:
        return status
    match = STATUS_CODE_RE.search(str(exception))
    return int(match.group(1)) if match is not None else None


def _sdk_error_attributes(
    exception: BaseException,
    *,
    operation: str,
    sandbox_id: str,
    attempt_number: int | None = None,
    max_attempts: int | None = None,
    sleep_s: float | None = None,
) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "provider": OpenSandboxProvider.name,
        "operation": operation,
        "sandbox_id": sandbox_id,
        "error_type": type(exception).__name__,
        "error_message": str(exception)[:500],
    }
    status_code = _exception_status_code(exception)
    if status_code is not None:
        attrs["status_code"] = status_code
    if attempt_number is not None:
        attrs["attempt_number"] = attempt_number
    if max_attempts is not None:
        attrs["max_attempts"] = max_attempts
    if sleep_s is not None:
        attrs["next_sleep_s"] = sleep_s
    return attrs


def _is_request_timeout(exception: BaseException) -> bool:
    """Whether an SDK create failure is the transport's request timeout on the create request itself.

    The request outlived the SDK's request timeout, so the sandbox it asked for may exist without the
    client ever learning its id, exactly as when the provider's own attempt budget fires. The SDK wraps
    transport errors (``SandboxInternalException`` with the httpx timeout as its cause; newer SDKs raise a
    ``SandboxTimeoutException``), so the cause chain is inspected. A connect or pool timeout sent no request
    and leaves nothing behind; a readiness timeout is raised with the id known and the sandbox already killed.
    """
    try:
        import httpx

        sent_timeouts: tuple[type[BaseException], ...] = (TimeoutError, httpx.TimeoutException)
        unsent_timeouts: tuple[type[BaseException], ...] = (httpx.ConnectTimeout, httpx.PoolTimeout)
    except ModuleNotFoundError:
        sent_timeouts, unsent_timeouts = (TimeoutError,), ()
    seen: set[int] = set()
    current: BaseException | None = exception
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, unsent_timeouts):
            return False
        if isinstance(current, sent_timeouts) or type(current).__name__ == "SandboxTimeoutException":
            return True
        current = current.__cause__
    return False


def _is_create_request_timeout(exception: BaseException) -> bool:
    """Whether the request that timed out is the create request itself, ``POST .../sandboxes``.

    Once that request returns, the SDK deletes the sandbox it created when a later endpoint read or its readiness wait
    fails, so such a timeout leaves no sandbox behind either. Only the create request's own timeout says the service
    never took the sandbox up. HTTPX names the request a timeout ended; without one, the request is unknown.
    """
    import httpx

    for link in explicit_causes(exception):
        if isinstance(link, httpx.TimeoutException):
            try:
                request = link.request
            except RuntimeError:
                return False
            return request.method == "POST" and request.url.path.rstrip("/").endswith("/sandboxes")
    return False


def _request_was_not_sent(exception: BaseException) -> bool:
    """Whether the transport failed before the request left the client, so sending it again cannot run it twice.

    The innermost transport error in the cause chain decides, as in the SWE-bench Pro patch capture. The SDK wraps
    its client's error, and Gym's aiohttp transport re-raises every aiohttp connection error as
    ``httpx.ConnectError``, a reset after the request was written included; the aiohttp error underneath says
    whether the connection ever opened. httpx raises ``ConnectError`` and ``ConnectTimeout`` only while it opens a
    connection, and ``PoolTimeout`` while it waits for one.
    """
    import socket

    import httpx

    unsent: tuple[type[BaseException], ...] = (
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.PoolTimeout,
        ConnectionRefusedError,
        socket.gaierror,
    )
    sent: tuple[type[BaseException], ...] = (httpx.TransportError,)
    try:
        import aiohttp

        unsent += (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError)
        sent += (aiohttp.ClientError,)
    except ModuleNotFoundError:
        pass
    not_sent = False
    for link in explicit_causes(exception):
        if isinstance(link, unsent):
            not_sent = True
        elif isinstance(link, sent):
            not_sent = False
    return not_sent


def _is_retryable_create_error(
    exception: BaseException,
    *,
    config: "OpenSandboxCreateOutcomePolicy | None" = None,
    fail_fast_on_pending: bool = False,
) -> bool:
    """Select create recovery from observed facts and explicit boundary policy."""
    failure = (
        exception
        if isinstance(exception, NgFailureEvent)
        else opensandbox_failure(operation="create", cause=exception)
    )
    if failure.failure_kind == PROVIDER_CREATE_PENDING and fail_fast_on_pending:
        return False
    config = config or OpenSandboxCreateOutcomePolicy()
    return failure_outcome_policy(failure, config=config, classification=config.classification) == OutcomeAction.RETRY


def _retry_delay(error: BaseException | None, *, fallback: float, max_delay_s: float) -> float:
    """Bound this request's Retry-After without searching other failure events' causes."""
    if not isinstance(error, NgFailureEvent) or error.http_status != 429:
        return fallback
    import httpx
    from opensandbox.exceptions import SandboxApiException

    from nemo_gym.sandbox.providers._http_transport import _retry_after_seconds

    cause = error.__cause__
    if isinstance(cause, SandboxApiException):
        cause = cause.__cause__
    if isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code == 429:
        # Parsed waits are nonnegative; -1 preserves the polling fallback for an absent or invalid header.
        delay = _retry_after_seconds(cause.response.headers.get("Retry-After"), fallback=-1)
        return min(delay, max_delay_s) if delay >= 0 else fallback
    return fallback


def _is_deleted_output_error(exception: BaseException) -> bool:
    """Return whether a log read failed because execd's output file for the command is gone.

    execd keeps background output under ``os.TempDir()`` (``/tmp`` unless ``TMPDIR`` is set), so
    any command that empties ``/tmp`` deletes it, and the read fails with "error open combined
    output file for command <id>: ... no such file or directory". Rereading cannot bring it back.
    """
    if isinstance(exception, NgFailureEvent) and exception.__cause__ is not None:
        exception = exception.__cause__
    message = str(exception)
    return "combined output file" in message and "no such file or directory" in message


# The shortest wait before a failed lease renewal is tried again.
RENEW_RETRY_MIN_S = 1.0


def _renewal_retry_delay(remaining_s: float, *, interval_s: float, timeout_s: float) -> float:
    """How long to wait before a failed lease renewal is tried again, given what is left of the sandbox's TTL.

    Up to half of what is left once one more request's timeout is set aside, so the tries continue up to the
    expiry and come closer together as it nears: a full interval's wait after each failure could put the next try
    past it. The wait is jittered down to half of that, so sandboxes created together do not retry in step
    against a service that is down or recovering. Never longer than the interval, nor shorter than
    ``RENEW_RETRY_MIN_S``. Once the TTL has run out nothing is left to save, and the tries go back to the interval
    until the service says the sandbox is gone.
    """
    if remaining_s <= 0:
        return interval_s
    delay_s = min(interval_s, (remaining_s - timeout_s) / 2) * random.uniform(0.5, 1.0)
    return max(RENEW_RETRY_MIN_S, delay_s)


def _is_missing_sandbox_delete_error(exception: BaseException) -> bool:
    """Match kill errors meaning the sandbox is already gone (terminate's goal state).

    Only the terminate path may treat this as success; other operations must
    keep failing loudly on not-found.
    """
    if _exception_status_code(exception) == 404:
        return True
    message = str(exception).lower()
    return "sandbox_not_found" in message or ("sandbox" in message and "not found" in message)


def _snapshot_state(payload: Mapping[str, Any]) -> str:
    """A management API snapshot record's lifecycle state, lowercased; ``""`` when it reports none."""
    status = payload.get("status")
    state = status.get("state") if isinstance(status, dict) else None
    return str(state or payload.get("state") or "").lower()


def _is_snapshot_not_found(error: BaseException) -> bool:
    """Whether ``error``, or an error it was raised from or while handling, is the server's SNAPSHOT::NOT_FOUND.

    The create path wraps the SDK's error, so the code is read from every link of the chain: the SDK's structured
    ``error.code`` first, then the text.
    """
    seen: set[int] = set()
    pending: list[BaseException] = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if getattr(getattr(current, "error", None), "code", None) == SNAPSHOT_NOT_FOUND_CODE:
            return True
        if SNAPSHOT_NOT_FOUND_CODE in f"{current!s} {current!r}":
            return True
        pending.extend(link for link in (current.__cause__, current.__context__) if link is not None)
    return False


# ``SandboxError.UNEXPECTED_RESPONSE``: the code the SDK's ``SandboxApiException`` carries when the reply gave none.
SDK_UNPARSED_ERROR_CODE = "UNEXPECTED_RESPONSE"


def _is_http_not_found(error: BaseException) -> bool:
    """Whether ``error``, or an error it was raised from or while handling, is an SDK error for a bare HTTP 404.

    Bare means the SDK parsed no error code from the reply: its error carries none, or the placeholder code the
    SDK gives an error it was handed no code for. A 404 with a code says what is missing, such as
    ``KUBERNETES::SANDBOX_NOT_FOUND`` from the endpoint lookup that follows the create, and is not counted.
    """
    seen: set[int] = set()
    pending: list[BaseException] = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if getattr(current, "status_code", None) == 404:
            code = getattr(getattr(current, "error", None), "code", None)
            if code is None or code == SDK_UNPARSED_ERROR_CODE:
                return True
        pending.extend(link for link in (current.__cause__, current.__context__) if link is not None)
    return False


def _http_failure(status: int, body: str) -> str:
    """``HTTP <status>``, followed by the server's error body when it sent one."""
    return f"HTTP {status}: {body}" if body else f"HTTP {status}"


def _is_terminal_delete_error(error: BaseException) -> bool:
    # The SDK wraps transport failures, including PermissionError, in
    # exceptions whose outer text can misleadingly look transient or missing.
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (asyncio.CancelledError, PermissionError)) or _exception_status_code(current) in (
            401,
            403,
        ):
            return True
        current = current.__cause__
    return False


def _execution_outcome(
    execution: Any, *, operation: str, sandbox_id: str, execution_id: str | None = None
) -> tuple[int, str | None, str | None]:
    """Map a streamed SDK execution to ``(return_code, error_type, stderr_note)``.

    The SDK fills in ``exit_code=0`` itself once execd sends its completion
    event. A stream that ends without a terminal event has an unknown outcome,
    even if it contains partial logs or an error without an exit status.
    """
    if execution.exit_code is not None:
        if execution.exit_code != 0 or execution.error is None:
            return execution.exit_code, None, None
        reason = "OpenSandbox command reported both exit code 0 and an error"
    elif execution.error is not None:
        reason = "OpenSandbox command reported an error without an exit code"
    elif execution.complete is not None:
        return 0, None, None
    else:
        reason = "OpenSandbox command ended without an exit code, error or completion event"
    raise opensandbox_failure(
        operation=operation,
        sandbox_id=sandbox_id,
        execution_id=execution_id,
        failure_kind=PROVIDER_COMMAND_OUTCOME_UNKNOWN,
        reason=reason,
    )


def _launch_failure_message(execution: Any) -> str | None:
    """execd's message for a command it could not start, never user stdout/stderr or exception prose."""
    error = getattr(execution, "error", None)
    message = getattr(error, "value", None)
    name = getattr(error, "name", None)
    # Background launch failures use the controller's SSE RuntimeError envelope.
    prefix = "error running commands failed to start commands: "
    if name == "RuntimeError" and isinstance(message, str) and message.startswith(prefix):
        message = message.removeprefix(prefix)
    elif name != "CommandExecError":
        return None
    if getattr(execution, "exit_code", None) is not None or not isinstance(message, str):
        return None
    return message


def _root_launch_refusal(execution: Any, *, uid: int | None) -> SandboxExecResult | None:
    """Recognize execd's pre-launch refusal to switch to root."""
    message = _launch_failure_message(execution)
    if uid == 0 and message is not None and _ROOT_LAUNCH_REFUSAL.fullmatch(message):
        # 125 is a non-process sentinel: there was no child to return an exit status.
        return SandboxExecResult(None, message, 125, error_type="user_switch_unavailable")
    return None


def _unstartable_program(command: str | list[str], message: object) -> SandboxExecResult | None:
    """The command failure for an argument list whose program execd could not start, with a shell's exit status.

    ``message`` is execd's launch failure message. None for shell text, where the program execd could not start is
    the sandbox's shell and not the command's, and for a launch that failed for another reason.
    """
    if isinstance(command, str) or not isinstance(message, str):
        return None
    if _PROGRAM_NOT_FOUND.fullmatch(message):
        return_code = 127
    elif _PROGRAM_NOT_EXECUTABLE.fullmatch(message):
        return_code = 126
    else:
        return None
    return SandboxExecResult(stdout=None, stderr=message, return_code=return_code, error_type=None)


def _log_create_retry(retry_state: Any) -> None:
    exception = retry_state.outcome.exception() if retry_state.outcome else None
    sleep_s = retry_state.next_action.sleep if retry_state.next_action else None
    LOGGER.warning(
        "Retrying OpenSandbox sandbox create after attempt %s; next_sleep_s=%s; error=%r",
        retry_state.attempt_number,
        sleep_s,
        exception,
    )
    if is_metrics_exporter_active():
        record_sandbox_create_retry(provider="opensandbox")


def _log_operation_retry(retry_state: Any, *, operation: str = "?", sandbox_id: str | None = "?") -> None:
    # operation + sandbox_id make an absorbed create-probe retry distinguishable
    # from a failing agent exec; without them every 502 retry looks identical.
    exception = retry_state.outcome.exception() if retry_state.outcome else None
    sleep_s = retry_state.next_action.sleep if retry_state.next_action else None
    LOGGER.warning(
        "Retrying OpenSandbox SDK operation after attempt %s; next_sleep_s=%s; operation=%s; sandbox_id=%s; error=%r",
        retry_state.attempt_number,
        sleep_s,
        operation,
        sandbox_id,
        exception,
    )


def _string_map(values: Mapping[str, Any]) -> dict[str, str]:
    return {str(key): str(value) for key, value in values.items()}


def _resource_quantity(value: float | int) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _resource_map(resources: SandboxResources) -> dict[str, str]:
    values: dict[str, str] = {}
    if resources.cpu is not None:
        values["cpu"] = _resource_quantity(resources.cpu)
    if resources.memory_mib is not None:
        values["memory"] = f"{resources.memory_mib}Mi"
    if resources.disk_gib is not None:
        values["ephemeral-storage"] = f"{resources.disk_gib}Gi"
    if resources.gpu is not None:
        values["gpu"] = str(resources.gpu)
    if resources.gpu_type is not None:
        values["gpu_type"] = resources.gpu_type
    return values


def _metadata_value(value: Any) -> str:
    return sanitize_label_value(value)


def _metadata_map(values: dict[str, Any]) -> dict[str, str]:
    return {str(key): _metadata_value(value) for key, value in values.items()}


def _normalize_spec(spec: SandboxSpec) -> SandboxSpec:
    return replace(
        spec,
        env=_string_map(spec.env),
        metadata=_metadata_map(spec.metadata),
    )


def _to_platform_spec(platform: dict[str, Any]) -> Any:
    _, _, _, PlatformSpec, _ = _require_opensandbox_sdk()
    return PlatformSpec(**platform)


def _to_network_policy(network_policy: Mapping[str, Any]) -> Any:
    from opensandbox.models.sandboxes import NetworkPolicy

    return NetworkPolicy.model_validate(network_policy)


def _sdk_keeps_rule_ports() -> bool:
    """Whether the installed SDK's network rule has ``ports``; an SDK without the field drops it without an error."""
    from opensandbox.models.sandboxes import NetworkRule as SdkNetworkRule

    return "ports" in SdkNetworkRule.model_fields


def _check_hostname(name: str) -> None:
    """Refuse a name that cannot go into a hosts file as a peer alias."""
    if len(name) > 253 or not all(
        re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9_-]{0,61}[A-Za-z0-9])?", label) for label in name.split(".")
    ):
        raise ValueError(f"Invalid sandbox hostname: {name!r}")


def _to_volumes(volumes: list[Mapping[str, Any]]) -> list[Any]:
    _, _, _, _, Volume = _require_opensandbox_sdk()
    return [Volume(**dict(volume)) for volume in volumes]


def _to_image_spec(image: str, image_auth: Mapping[str, Any] | None) -> Any:
    if image_auth is None:
        return image
    from opensandbox.models.sandboxes import SandboxImageAuth, SandboxImageSpec

    return SandboxImageSpec(image, auth=SandboxImageAuth(**dict(image_auth)))


def _to_sandbox_status(state: Any) -> SandboxStatus:
    normalized = str(state or "").lower()
    if normalized in {"active", "ready", "running"}:
        return SandboxStatus.RUNNING
    if normalized == "paused":
        return SandboxStatus.PAUSED
    if normalized in {"creating", "initializing", "pausing", "pending", "resuming", "starting"}:
        return SandboxStatus.STARTING
    if normalized in {"completed", "deleted", "exited", "stopped", "terminated"}:
        return SandboxStatus.STOPPED
    if normalized in {"crashed", "error", "failed", "unhealthy"}:
        return SandboxStatus.ERROR
    return SandboxStatus.UNKNOWN


def split_domain_scheme(domain: str) -> tuple[str, str | None]:
    """Split a configured OpenSandbox domain into ``(domain, scheme)``.

    ``"https://sandbox.example:8080/prefix/"`` -> ``("sandbox.example:8080/prefix", "https")``;
    a bare host is returned unchanged with scheme ``None``. Surrounding whitespace
    is stripped either way. Only ``scheme://host[:port][/path-prefix]`` is accepted:
    other schemes, a missing host, or a query string / fragment raise ``ValueError``.
    """
    domain = domain.strip()
    if "://" not in domain:
        return domain, None
    parts = urlsplit(domain)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"connection.domain {domain!r} has unsupported scheme {parts.scheme!r}; use http or https")
    if not parts.netloc:
        raise ValueError(f"connection.domain {domain!r} has no host")
    if parts.query or parts.fragment:
        raise ValueError(
            f"connection.domain {domain!r} must not carry a query string or fragment; "
            "use scheme://host[:port][/path-prefix]"
        )
    # Keep any path prefix (a reverse proxy may mount the server under one); the SDK appends /v1.
    return parts.netloc + parts.path.rstrip("/"), scheme


@dataclass
class OpenSandboxConnectionConfig:
    """OpenSandbox server connection settings.

    With the legacy httpx backend, ``keepalive_expiry_s`` must stay below the
    server's own keep-alive idle timeout (uvicorn defaults to 5s), or sockets are reused after the
    server has closed them; null falls back to the SDK's default transport only
    when certificate verification is enabled and pooling is not disabled.
    ``transport_backend=aiohttp`` uses Gym's global client and connector limits;
    provider-local pooling settings apply only to ``transport_backend=httpx``.
    With the explicit legacy combination ``transport_backend=httpx``,
    ``keepalive_expiry_s=None`` and ``tls_verify=True`` (pooling enabled), the
    SDK owns its default transport. SDK 0.1.15 then discards command-status 410
    bodies; lifecycle evidence remains available independently of that response.
    ``tls_verify`` applies to every connection the provider opens (SDK transport
    and PTY sockets) and is off by
    default. A ``ca_bundle_path`` enables verification with that PEM bundle
    for this provider only, even when ``tls_verify`` is left at its default.
    ``domain`` may carry its scheme (``https://sandbox.example``). The scheme is
    moved into ``protocol`` and takes precedence over a configured ``protocol``,
    so every URL the provider builds itself (the PTY WebSocket target) agrees
    with the SDK's base URL; the SDK receives the host plus any path prefix
    (``sandbox.example:8080/prefix``). The SDK would accept a scheme in
    ``domain`` on its own, but the provider reads ``protocol`` directly, hence
    the normalization here. Only ``scheme://host[:port][/path-prefix]`` is
    accepted: a query string or fragment is a configuration error.
    """

    domain: str | None = None
    api_key: str | None = None
    protocol: str | None = None
    request_timeout_s: int | None = None
    use_server_proxy: bool = False
    # Open a fresh connection per request. Set this behind a load balancer that
    # silently reaps idle pooled connections, where reusing one hangs the SDK.
    # Costs a handshake per request; otherwise harmless.
    disable_connection_pooling: bool = False
    keepalive_expiry_s: float | None = 3.0
    max_keepalive_connections: int = 20
    max_connections: int | None = 100
    connect_retries: int = 2
    transport_backend: str = "aiohttp"
    tls_verify: bool = False
    ca_bundle_path: str | None = None

    def __post_init__(self) -> None:
        if self.domain is None:
            return
        self.domain, scheme = split_domain_scheme(self.domain)
        if scheme is not None:
            self.protocol = scheme


# Shared with the other providers that forward attribution as Kubernetes labels.
OpenSandboxAttributionConfig = AttributionConfig


class OpenSandboxOutcomePolicy(OutcomePolicyConfig):
    """Runtime request policy; execution separately enforces replay safety and budgets."""

    supported_actions: ClassVar[frozenset[OutcomeAction]] = frozenset({OutcomeAction.RETRY, OutcomeAction.FAIL})
    classification: FailureClassificationConfig = Field(default_factory=FailureClassificationConfig)

    by_failure_kind: dict[str, OutcomeAction] = Field(
        default_factory=lambda: {
            PROVIDER_IO_TIMEOUT: OutcomeAction.RETRY,
            PROVIDER_UNAVAILABLE: OutcomeAction.RETRY,
        }
    )
    by_status_code: dict[int, OutcomeAction] = Field(
        default_factory=lambda: {
            **dict.fromkeys((408, 409, 425, 429, 500, 502, 503, 504), OutcomeAction.RETRY),
            410: OutcomeAction.FAIL,
        }
    )
    default_action: OutcomeAction = OutcomeAction.FAIL

    @model_validator(mode="after")
    def validate_status_codes(self) -> "OpenSandboxOutcomePolicy":
        if any(not 400 <= status <= 599 for status in self.by_status_code):
            raise ValueError("Policy HTTP statuses must be in 400..599")
        return self


class OpenSandboxCreateOutcomePolicy(OpenSandboxOutcomePolicy):
    """Create/reconnect defaults; pending fail-fast remains an explicit execution constraint."""

    by_failure_kind: dict[str, OutcomeAction] = Field(
        default_factory=lambda: {
            PROVIDER_IO_TIMEOUT: OutcomeAction.RETRY,
            PROVIDER_UNAVAILABLE: OutcomeAction.RETRY,
            PROVIDER_INTERNAL_ERROR: OutcomeAction.RETRY,
            PROVIDER_CREATE_TIMEOUT: OutcomeAction.RETRY,
            PROVIDER_CREATE_PENDING: OutcomeAction.RETRY,
            PROVIDER_NOT_READY: OutcomeAction.RETRY,
        }
    )


@dataclass(frozen=True)
class OpenSandboxCreateConfig:
    """OpenSandbox create/reconnect retry settings."""

    outcome_policy: OpenSandboxCreateOutcomePolicy = field(
        default_factory=OpenSandboxCreateOutcomePolicy, kw_only=True
    )
    request_timeout_s: int | None = None
    timeout_s: float | None = None
    retries: int = 2
    retry_delay_s: float = 5.0
    retry_max_delay_s: float = 60.0
    # A create whose sandbox was still Pending at the timeout is retried like any other timeout (Pending also
    # covers a full cluster and an image still pulling). Set true to report it once instead, when the specs
    # are known to be placeable and a pod still Pending at the ready timeout means a request above a limit.
    fail_fast_on_pending: bool = False
    # A create request that times out with no sandbox recorded for it is one the service never took up; a capacity
    # wait leaves a Pending sandbox instead. After this many on the deployment since it last created a sandbox, a
    # failed create is reported at once instead of retried, until a create succeeds. 0 turns this off.
    fail_fast_after_unrecorded_creates: int = 0
    image_pull_policy: str | None = DEFAULT_IMAGE_PULL_POLICY
    skip_health_check: bool = False
    connect_attempt_timeout_s: float = 30.0
    connect_poll_s: float = 2.0
    # Refresh a created sandbox's TTL while this provider owns its handle.
    # This does not change task/command timeouts or renew borrowed handles.
    renew_interval_s: float | None = None
    # A lease: each sandbox is created with this TTL, capped by the spec's ``ttl_s``, and every renewal sets it to
    # now plus this TTL again, never past the spec's lifetime. The sandbox lives while the creating process renews
    # it, so the service deletes a crashed process's sandboxes within one TTL instead of at the end of the spec's
    # lifetime. A renewal that fails is logged and tried again before the lease runs out. Requires ``renew_interval_s``.
    renew_ttl_s: float | None = None
    # Per-call budget of one renewal: a hung renew must not use up the TTL it extends.
    # Unset, the connection's request timeout applies (60 s without one).
    renew_timeout_s: float | None = None
    # The egress rule (see ``NetworkRule``) of a sandbox whose provider_options names no network_policy.
    # ``model_only``, the default, denies all egress but the hosts of the run's model servers and ``allowed_hosts``;
    # ``no_network`` and ``hosts_only`` allow only ``allowed_hosts``; ``inherit`` sends no policy.
    network_rule: NetworkRule = field(default="model_only", kw_only=True)
    allowed_hosts: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.outcome_policy, OpenSandboxCreateOutcomePolicy):
            object.__setattr__(
                self, "outcome_policy", OpenSandboxCreateOutcomePolicy.model_validate(self.outcome_policy)
            )
        if self.image_pull_policy is not None:
            validate_image_pull_policy(self.image_pull_policy)
        object.__setattr__(
            self, "allowed_hosts", check_default_network("create", self.network_rule, self.allowed_hosts)
        )
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError("create.timeout_s must be > 0")
        if self.renew_interval_s is not None and (
            not math.isfinite(self.renew_interval_s) or self.renew_interval_s <= 0
        ):
            raise ValueError("create.renew_interval_s must be finite and > 0")
        if self.renew_ttl_s is not None:
            if not math.isfinite(self.renew_ttl_s) or self.renew_ttl_s <= 0:
                raise ValueError("create.renew_ttl_s must be finite and > 0")
            if self.renew_interval_s is None or self.renew_interval_s >= self.renew_ttl_s:
                raise ValueError("create.renew_ttl_s requires a shorter create.renew_interval_s")
        if self.renew_timeout_s is not None and (not math.isfinite(self.renew_timeout_s) or self.renew_timeout_s <= 0):
            raise ValueError("create.renew_timeout_s must be finite and > 0")
        if self.retries < 0:
            raise ValueError("create.retries must be >= 0")
        if self.fail_fast_after_unrecorded_creates < 0:
            raise ValueError("create.fail_fast_after_unrecorded_creates must be >= 0")
        if self.retry_delay_s < 0:
            raise ValueError("create.retry_delay_s must be >= 0")
        if self.retry_max_delay_s < 0:
            raise ValueError("create.retry_max_delay_s must be >= 0")
        if self.connect_attempt_timeout_s <= 0:
            raise ValueError("create.connect_attempt_timeout_s must be > 0")
        if self.connect_poll_s <= 0:
            raise ValueError("create.connect_poll_s must be > 0")


@dataclass(frozen=True)
class OpenSandboxProbeConfig:
    """Post-create probe settings."""

    command: str | None = "printf nemo-gym-sandbox-ready"
    expected_stdout: str | None = "nemo-gym-sandbox-ready"
    timeout_s: int = 30
    deadline_s: float | None = None
    stable_count: int = 1
    stable_delay_s: float = 0.0
    user: str | int | None = None

    def __post_init__(self) -> None:
        if self.command is not None and self.timeout_s <= 0:
            raise ValueError("probe.timeout_s must be > 0")
        if self.deadline_s is not None and self.deadline_s <= 0:
            raise ValueError("probe.deadline_s must be > 0")
        if self.stable_count < 1:
            raise ValueError("probe.stable_count must be >= 1")
        if self.stable_delay_s < 0:
            raise ValueError("probe.stable_delay_s must be >= 0")


@dataclass(frozen=True)
class OpenSandboxOperationConfig:
    """Retry and timeout settings for SDK operations after create."""

    retries: int = 3
    retry_delay_s: float = 1.0
    retry_max_delay_s: float = 15.0
    command_retries: int = 0
    outcome_policy: OpenSandboxOutcomePolicy | Mapping[str, Any] = field(default_factory=OpenSandboxOutcomePolicy)
    command_timeout_headroom_s: float = 60.0
    status_recovery_timeout_s: float = 300.0
    exec_hard_cap_slack_s: float = 30.0
    close_timeout_s: float | None = 30.0
    pause_resume_timeout_s: float = 600.0
    # Poll short status/log requests instead of holding one SSE stream open for
    # the whole command. Set this behind a load balancer that caps stream
    # duration, which would otherwise drop the stream and hang the client.
    background_exec: bool = False
    # Backs off from initial to interval.
    background_poll_initial_s: float = 0.25
    background_poll_interval_s: float = 2.0
    # Inside a checkpoint polling scope only: command polls of that sandbox wake at once and then poll at least
    # this often, so a harness stopped for a checkpoint is seen to end promptly. Other commands keep their backoff.
    checkpoint_background_poll_interval_s: float = 1.0
    # Create-to-ready budget of one snapshot, which pushes the sandbox's layers to the registry. A sandbox
    # checkpointer retries a snapshot that is not ready in time, so a controller's commit deadline must cover its
    # snapshot attempts times this timeout.
    snapshot_timeout_s: float = 240.0
    # The management API can answer 404 for a snapshot it has only just created. Until a lookup first finds it, a
    # 404 is waited out for this long, within snapshot_timeout_s; 0 fails on the first 404.
    snapshot_lookup_grace_s: float = 60.0
    # Budget of one management API request for a snapshot (lookup, delete, listing page). These are small requests,
    # so a server that does not answer is retried within the caller's budget instead of holding one request for
    # the connection's request timeout, which is tuned for long submits.
    snapshot_request_timeout_s: float = 30.0
    # Budget of one whole snapshot listing (every page and its retries) and of one whole snapshot delete (its
    # confirming lookups and retries). A release of dropped checkpoints holds up the next checkpoint while it
    # lists and deletes, so a server that answers slowly or not at all fails the listing or the delete here
    # instead of after every per-request retry; what a failed one leaves is deleted by the next release.
    snapshot_list_timeout_s: float = 300.0
    snapshot_delete_timeout_s: float = 120.0
    # Per-request budget for background-command status polls, which are small
    # idempotent GETs: without their own short budget, each poll against an
    # unreachable sandbox hangs for the shared request timeout (tuned for long
    # submits) before failing. None falls back to that shared budget.
    status_poll_timeout_s: float | None = 10.0

    def __post_init__(self) -> None:
        if not isinstance(self.outcome_policy, OpenSandboxOutcomePolicy):
            object.__setattr__(self, "outcome_policy", OpenSandboxOutcomePolicy.model_validate(self.outcome_policy))
        for name in ("command_timeout_headroom_s", "status_recovery_timeout_s", "exec_hard_cap_slack_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"operations.{name} must be finite and >= 0")
        if self.retries < 0:
            raise ValueError("operations.retries must be >= 0")
        if self.retry_delay_s < 0:
            raise ValueError("operations.retry_delay_s must be >= 0")
        if self.retry_max_delay_s < 0:
            raise ValueError("operations.retry_max_delay_s must be >= 0")
        if self.command_retries < 0:
            raise ValueError("operations.command_retries must be >= 0")
        if self.close_timeout_s is not None and self.close_timeout_s <= 0:
            raise ValueError("operations.close_timeout_s must be > 0")
        if self.pause_resume_timeout_s <= 0:
            raise ValueError("operations.pause_resume_timeout_s must be > 0")
        if self.background_poll_interval_s <= 0:
            raise ValueError("operations.background_poll_interval_s must be > 0")
        if self.background_poll_initial_s <= 0:
            raise ValueError("operations.background_poll_initial_s must be > 0")
        if (
            not math.isfinite(self.checkpoint_background_poll_interval_s)
            or self.checkpoint_background_poll_interval_s <= 0
        ):
            raise ValueError("operations.checkpoint_background_poll_interval_s must be finite and > 0")
        if not math.isfinite(self.snapshot_timeout_s) or self.snapshot_timeout_s <= 0:
            raise ValueError("operations.snapshot_timeout_s must be finite and > 0")
        if not math.isfinite(self.snapshot_lookup_grace_s) or self.snapshot_lookup_grace_s < 0:
            raise ValueError("operations.snapshot_lookup_grace_s must be finite and >= 0")
        for name in ("snapshot_request_timeout_s", "snapshot_list_timeout_s", "snapshot_delete_timeout_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"operations.{name} must be finite and > 0")
        if self.status_poll_timeout_s is not None and self.status_poll_timeout_s <= 0:
            raise ValueError("operations.status_poll_timeout_s must be > 0")


@dataclass(frozen=True)
class OpenSandboxDiagnosticsConfig:
    """Optional control-plane checks after a command loses backend status.

    Background status recovery shares ``timeout_s`` across diagnostic I/O only;
    status requests and polling delays do not spend that diagnostic budget.
    Every lookup also stays within the original status-recovery deadline.
    """

    inspect_oom: bool = False
    timeout_s: float = 5.0
    request_timeout_s: float = 2.0
    poll_interval_s: float = 0.5

    def __post_init__(self) -> None:
        for name in ("timeout_s", "request_timeout_s", "poll_interval_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"diagnostics.{name} must be finite and > 0")
        if not isinstance(self.inspect_oom, bool):
            raise TypeError("diagnostics.inspect_oom must be a bool")


@dataclass(frozen=True)
class OpenSandboxProviderOptions:
    """Recognized per-sandbox create options read from ``SandboxSpec.provider_options``.

    ``image_auth``, ``network_policy``, ``platform``, and ``volumes`` entries are passed through to the
    OpenSandbox SDK, so their inner fields are validated by the SDK rather than here.
    """

    image_auth: Mapping[str, Any] | None = None
    network_policy: Mapping[str, Any] | None = None
    platform: Mapping[str, Any] | None = None
    snapshot_id: str | None = None
    volumes: tuple[Mapping[str, Any], ...] = ()
    skip_health_check: bool | None = None
    extensions: Mapping[str, str] = field(default_factory=dict)
    # Scheduling requests use SandboxSpec.resources keys. "limits" explicitly
    # mirrors each sandbox's limits; omission leaves defaulting to the server.
    resource_requests: Mapping[str, Any] | Literal["limits"] | None = None

    @classmethod
    def from_mapping(cls, options: Mapping[str, Any] | None) -> "OpenSandboxProviderOptions":
        if options is None:
            return cls()
        if not isinstance(options, Mapping):
            raise SandboxProviderOptionTypeError("OpenSandbox provider_options must be a mapping")

        allowed = set(cls.__dataclass_fields__)
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(
                f"Unknown OpenSandbox provider option(s): {', '.join(sorted(unknown))}. "
                f"Supported: {', '.join(sorted(allowed))}"
            )

        platform = options.get("platform")
        if platform is not None and not isinstance(platform, Mapping):
            raise SandboxProviderOptionTypeError("OpenSandbox provider option 'platform' must be a mapping")
        image_auth = options.get("image_auth")
        if image_auth is not None and not isinstance(image_auth, Mapping):
            raise SandboxProviderOptionTypeError("OpenSandbox provider option 'image_auth' must be a mapping")
        network_policy = options.get("network_policy")
        if network_policy is not None and not isinstance(network_policy, Mapping):
            raise SandboxProviderOptionTypeError("OpenSandbox provider option 'network_policy' must be a mapping")
        snapshot_id = options.get("snapshot_id")
        if snapshot_id is not None and not isinstance(snapshot_id, str):
            raise SandboxProviderOptionTypeError("OpenSandbox provider option 'snapshot_id' must be a string")
        volumes = options.get("volumes") or ()
        if not isinstance(volumes, (list, tuple)) or not all(isinstance(volume, Mapping) for volume in volumes):
            raise SandboxProviderOptionTypeError("OpenSandbox provider option 'volumes' must be a list of mappings")
        skip_health_check = options.get("skip_health_check")
        if skip_health_check is not None and not isinstance(skip_health_check, bool):
            raise SandboxProviderOptionTypeError("OpenSandbox provider option 'skip_health_check' must be a bool")
        extensions = options.get("extensions", {})
        if not isinstance(extensions, Mapping):
            raise SandboxProviderOptionTypeError("OpenSandbox provider option 'extensions' must be a mapping")
        resource_requests = options.get("resource_requests")
        if (
            resource_requests is not None
            and resource_requests != "limits"
            and not isinstance(resource_requests, Mapping)
        ):
            raise SandboxProviderOptionTypeError(
                "OpenSandbox provider option 'resource_requests' must be a mapping or 'limits'"
            )

        return cls(
            image_auth=dict(image_auth) if image_auth is not None else None,
            network_policy=dict(network_policy) if network_policy is not None else None,
            platform=dict(platform) if platform is not None else None,
            snapshot_id=snapshot_id,
            volumes=tuple(dict(volume) for volume in volumes),
            skip_health_check=skip_health_check,
            extensions=_string_map(dict(extensions)),
            resource_requests=dict(resource_requests) if isinstance(resource_requests, Mapping) else resource_requests,
        )


@dataclass
class OpenSandboxNetworkingConfig:
    """Operator declarations about direct sandbox connectivity and control-plane egress enforcement.

    ``enabled`` says that direct sandbox IPs are mutually reachable, and ``rule_ports_enforced`` that the egress
    layer applies the ``ports`` of a network policy rule. Without the second, an allow rule for a sidecar would open
    every port of it, its exec daemon included, so a sandbox with a network policy cannot be given a sidecar it may
    reach.
    """

    enabled: bool = False
    rule_ports_enforced: bool = False
    loopback_forwarding: bool = False
    python_executable: str = "python3"
    setup_command: str | None = None
    enforces_network_policy: bool = True


@dataclass
class OpenSandboxImagesConfig:
    """Operator image policy for every sandbox this provider creates.

    ``rewrites`` are ordered ``{from, to}`` prefix rules (a mirror, or a derived image that adds what a
    deployment needs); ``auth`` maps an image prefix to ``{username, password}``, longest prefix wins.
    Tasks and servers keep naming the published image; the deployment decides what is pulled.
    """

    rewrites: list[dict[str, str]] = field(default_factory=list)
    auth: dict[str, dict[str, str]] = field(default_factory=dict)

    def resolve(self, image: str | None) -> tuple[str | None, dict[str, str] | None]:
        resolved = rewrite_image(image, self.rewrites)
        if resolved is None:
            return None, None
        prefix = max((p for p in self.auth if resolved.startswith(p)), key=len, default=None)
        return resolved, dict(self.auth[prefix]) if prefix is not None else None


@dataclass
class OpenSandboxSetupConfig:
    """Commands run as root in every new sandbox before it is handed out.

    For repairs the deployment owns rather than the task: an end-of-life distro pointed at its archive,
    a tool the platform needs in every image. A failing command fails the create.
    """

    commands: list[str] = field(default_factory=list)
    timeout_s: float = 600.0
    # Environment set in every sandbox this provider creates, under the spec's own variables. For
    # platform knobs such as the exec daemon's grace period, never for task or dataset settings.
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class OpenSandboxRuntimeRequirementsConfig:
    """Operator-supplied capability probes and create-time runtime metadata."""

    capability_probes: dict[str, str] = field(default_factory=dict)
    capability_metadata: dict[str, dict[str, str]] = field(default_factory=dict)
    shm_size_metadata_key: str | None = None


@dataclass
class OpenSandboxSharedStorageConfig:
    """Shared host mount and optional deployment-specific placement metadata."""

    host_path: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


def _names_command(run: Callable[..., Awaitable[SandboxExecResult]]) -> Callable[..., Awaitable[SandboxExecResult]]:
    """Name the command in the failure of its sandbox that ends ``run``."""

    @functools.wraps(run)
    async def named(
        self: "OpenSandboxProvider", handle: SandboxHandle, command: str | Sequence[str], **kwargs: Any
    ) -> SandboxExecResult:
        with names_command(handle.sandbox_id, command):
            return await run(self, handle, command, **kwargs)

    return named


class OpenSandboxProvider:
    """Provider backed by the OpenSandbox SDK/server API."""

    name = "opensandbox"
    # A snapshot is a filesystem image: a sandbox created from it starts its processes anew.
    capabilities: SandboxCapabilities = SandboxCapabilities(
        snapshot_keeps=frozenset({"files"}), network_rules=NETWORK_RULES
    )

    @classmethod
    def capabilities_for_config(cls, config: Mapping[str, Any]) -> SandboxCapabilities:
        """Advertise restricted rules unless the deployment says it does not enforce allowlists at the packet level."""
        networking = _coerce_config(config.get("networking"), OpenSandboxNetworkingConfig)
        if networking.enforces_network_policy is not True:
            return replace(cls.capabilities, network_rules=frozenset({"inherit"}))
        return cls.capabilities

    def network_options(
        self, rule: NetworkRule, hosts: Sequence[str], provider_options: Mapping[str, Any]
    ) -> dict[str, Any]:
        """``provider_options`` with a ``network_policy`` for ``rule``: deny by default and allow only ``hosts``.

        Restricted rules require a deployment with declared packet-level enforcement.
        """
        if rule == "inherit":
            return dict(provider_options)
        if rule not in self.capabilities.network_rules:
            raise ValueError(f"OpenSandbox network {rule!r} requires networking.enforces_network_policy: true")
        return {**provider_options, "network_policy": allowlist_policy(hosts)}

    def __init__(
        self,
        *,
        connection: OpenSandboxConnectionConfig | Mapping[str, Any] | None = None,
        create: OpenSandboxCreateConfig | Mapping[str, Any] | None = None,
        probe: OpenSandboxProbeConfig | Mapping[str, Any] | None = None,
        operations: OpenSandboxOperationConfig | Mapping[str, Any] | None = None,
        diagnostics: OpenSandboxDiagnosticsConfig | Mapping[str, Any] | None = None,
        attribution: OpenSandboxAttributionConfig | Mapping[str, Any] | None = None,
        networking: OpenSandboxNetworkingConfig | Mapping[str, Any] | None = None,
        shared_storage: OpenSandboxSharedStorageConfig | Mapping[str, Any] | None = None,
        runtime_requirements: OpenSandboxRuntimeRequirementsConfig | Mapping[str, Any] | None = None,
        images: OpenSandboxImagesConfig | Mapping[str, Any] | None = None,
        setup: OpenSandboxSetupConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self._connection = _coerce_config(connection, OpenSandboxConnectionConfig)
        bundle = self._connection.ca_bundle_path
        if bundle is not None and (not isinstance(bundle, str) or not bundle.strip()):
            raise ValueError("connection.ca_bundle_path must be a non-empty PEM file path")
        self._tls: ssl.SSLContext | bool = (
            ssl.create_default_context(cafile=bundle) if bundle is not None else self._connection.tls_verify
        )
        self._create = _coerce_config(create, OpenSandboxCreateConfig)
        self._probe = _coerce_config(probe, OpenSandboxProbeConfig)
        self._operations = _coerce_config(operations, OpenSandboxOperationConfig)
        self._diagnostics = _coerce_config(diagnostics, OpenSandboxDiagnosticsConfig)
        self._attribution = _coerce_config(attribution, OpenSandboxAttributionConfig)
        self._networking = _coerce_config(networking, OpenSandboxNetworkingConfig)
        self.capabilities = self.capabilities_for_config({"networking": self._networking})
        self._shared_storage = _coerce_config(shared_storage, OpenSandboxSharedStorageConfig)
        self._runtime_requirements = _coerce_config(runtime_requirements, OpenSandboxRuntimeRequirementsConfig)
        self._images = _coerce_config(images, OpenSandboxImagesConfig)
        self._setup = _coerce_config(setup, OpenSandboxSetupConfig)
        # Reuse the adapter for this provider's SDK clients. The aiohttp adapter
        # borrows Gym's global session; only the legacy httpx adapter owns a pool.
        self._transport: Any | None = None
        # Sessions own aiohttp clients that only close() releases: aclose()
        # sweeps any still open; ended ones are retired on the next create/attach.
        self._pty_sessions: set[Any] = set()
        self._renewals: dict[str, asyncio.Task[None]] = {}
        # Creates whose caller gave up; each deletes its sandbox once the server answers.
        self._abandoned_creates: set[asyncio.Task[None]] = set()
        # Event ids of the failed create attempts the service held no sandbox for: only these are ever reported as
        # provider_create_unrecorded.
        self._unrecorded_attempts: set[str] = set()
        # Background command polls by sandbox, and the checkpoint polling scopes open on each sandbox.
        self._command_polls: dict[str, set[_BackgroundCommandPoll]] = {}
        self._checkpoint_poll_scopes: dict[str, int] = {}
        self._parked_poll_scopes: dict[str, int] = {}
        # Each sidecar is a sandbox of its own; their handles by the main sandbox's id, then by sidecar name.
        self._sidecars: dict[str, dict[str, SandboxHandle]] = {}
        # Main sandboxes whose sidecar handles `connect` made, with how many connects share them; the last
        # `disconnect_handle` releases them. Handles of a sandbox this provider created are never counted here.
        self._connected_sidecars: dict[str, int] = {}
        # Main sandboxes already deleted by a close that left a sidecar behind; a repeated close skips them.
        self._deleted_with_sidecars_left: set[str] = set()
        # Sidecars that no longer existed when `connect` reattached their main sandbox, by its id.
        self._gone_sidecars: dict[str, set[str]] = {}

    def uploads_independent_of_execs(self) -> bool:
        """A foreground command holds one of the shared HTTP pool's connections for as long as it runs, so
        ``max_connections`` running commands leave an upload none; a background command is polled and holds none."""
        return self._operations.background_exec

    def exec_takes_argv(self) -> bool:
        """Whether execd gets an argument list as the process's argv (``SupportsSandboxExecArgv``).

        False when the installed SDK predates ``ARGV_SDK_REQUIREMENT``, the first that sends one. ``exec`` refuses
        a list then, and for a ``user`` name, which only ``su`` and so a shell can switch to.
        """
        return _sdk_sends_argv()

    def pull_policy_options(self, policy: str) -> dict[str, Any]:
        """Compose's ``pull_policy`` as the per-sandbox image pull policy extension (``_resolve_extensions`` lets a
        per-sandbox value win over the deployment default)."""
        mapped = {"always": "Always", "missing": "IfNotPresent", "never": "Never"}.get(policy)
        if mapped is None:
            raise ValueError(f"pull policy must be always, missing or never, got {policy!r}")
        return {
            "extensions": {IMAGE_PULL_POLICY_EXTENSION_KEY: mapped, IMAGE_PULL_POLICY_ANNOTATION_EXTENSION_KEY: mapped}
        }

    def validate_runtime_requirements(self, *, cap_add: tuple[str, ...], shm_size: int | None) -> dict[str, str]:
        """Reject requirements without an operator-configured implementation."""
        metadata = {}
        for capability in cap_add:
            if not self._runtime_requirements.capability_probes.get(capability, "").strip():
                raise NotImplementedError(f"OpenSandbox requires a capability probe for {capability!r}")
            metadata.update(self._runtime_requirements.capability_metadata.get(capability, {}))
        if shm_size is not None:
            if isinstance(shm_size, bool) or not isinstance(shm_size, int) or shm_size <= 0:
                raise ValueError("shm_size must be a positive number of bytes")
            key = self._runtime_requirements.shm_size_metadata_key
            if not key:
                raise NotImplementedError("OpenSandbox shm_size requires runtime_requirements.shm_size_metadata_key")
            metadata[key] = str(shm_size)
        return metadata

    async def configure_runtime(
        self, handle: SandboxHandle, *, cap_add: tuple[str, ...], shm_size: int | None
    ) -> None:
        """Probe capabilities and verify the shared memory allocated at creation."""
        self.validate_runtime_requirements(cap_add=cap_add, shm_size=shm_size)
        commands = [
            (capability, self._runtime_requirements.capability_probes[capability], "root") for capability in cap_add
        ]
        if shm_size is not None:
            size_check = (
                "set -- $(stat -fc '%S %b' /dev/shm); "
                f"expected=$((({shm_size} + $1 - 1) / $1 * $1)); "
                '[ "$(($1 * $2))" -eq "$expected" ]'
            )
            commands.append(("shm_size", size_check, None))
        for requirement, command, user in commands:
            result = await self.exec(handle, command, user=user, timeout_s=60)
            if result.return_code != 0:
                raise opensandbox_failure(
                    operation="configure_runtime",
                    exit_code=result.return_code if result.error_type is None else None,
                    failure_kind=PROVIDER_SETUP_FAILED,
                    sandbox_id=handle.sandbox_id,
                    reason=f"Sandbox {handle.sandbox_id!r} cannot satisfy {requirement}: "
                    f"stdout={result.stdout!r}; stderr={result.stderr!r}",
                )

    def validate_port_forwarding(self) -> None:
        """Require explicit deployment support for loopback TCP listeners."""
        if not self._networking.loopback_forwarding:
            raise NotImplementedError("OpenSandbox port forwarding requires networking.loopback_forwarding=true")
        if not self._operations.background_exec:
            raise NotImplementedError("OpenSandbox port forwarding requires operations.background_exec=true")

    async def forward_ports(
        self, handle: SandboxHandle, target_address: str, ports: tuple[int, ...], *, ready_file: str
    ) -> None:
        """Run loopback listeners in a foreground command owned by the collection."""
        self.validate_port_forwarding()
        from nemo_gym.sandbox.providers.opensandbox import _port_forward

        address = str(ipaddress.ip_address(target_address))
        validated_ports = SandboxSpec(ports=ports).ports
        if self._networking.setup_command:
            setup = await self.exec(handle, self._networking.setup_command, user="root", timeout_s=180)
            if setup.return_code != 0:
                raise opensandbox_failure(
                    operation="forward_ports",
                    exit_code=setup.return_code if setup.error_type is None else None,
                    failure_kind=PROVIDER_SETUP_FAILED,
                    sandbox_id=handle.sandbox_id,
                    reason=f"Sandbox {handle.sandbox_id!r} port forwarding setup failed: "
                    f"stdout={setup.stdout!r}; stderr={setup.stderr!r}",
                )
        command = shlex.join(
            [
                self._networking.python_executable,
                "-u",
                "-c",
                Path(_port_forward.__file__).read_text(),
                address,
                ready_file,
                *(str(port) for port in validated_ports),
            ]
        )
        result = await self.exec(handle, command, user="root", timeout_s=None)
        raise opensandbox_failure(
            operation="forward_ports",
            exit_code=result.return_code if result.error_type is None else None,
            failure_kind=PROVIDER_SETUP_FAILED,
            sandbox_id=handle.sandbox_id,
            reason=f"Sandbox {handle.sandbox_id!r} port forwarding exited ({result.return_code}): "
            f"stdout={result.stdout!r}; stderr={result.stderr!r}",
        )

    def validate_networking(self) -> None:
        """Require explicit deployment support for inter-sandbox networking."""
        if not self._networking.enabled:
            raise NotImplementedError("OpenSandbox networking requires networking.enabled=true")

    async def network_address(self, handle: SandboxHandle) -> str:
        """Resolve a direct container IP, independently of client proxy mode."""
        from opensandbox.constants import DEFAULT_EXECD_PORT

        self.validate_networking()
        # Sandbox.get_endpoint follows use_server_proxy; its service adapter
        # exposes the explicit direct lookup needed for peer connections.
        resolved = await self._await_sdk_operation(
            lambda: handle.raw._sandbox_service.get_sandbox_endpoint(handle.sandbox_id, DEFAULT_EXECD_PORT, False),
            operation="get_network_address",
            sandbox_id=handle.sandbox_id,
            timeout_s=self._connection.request_timeout_s,
            replay_safe=True,
        )
        endpoint = str(resolved.endpoint or "")
        parsed = urlsplit(endpoint if "://" in endpoint else f"http://{endpoint}")
        if (
            resolved.headers
            or parsed.port != DEFAULT_EXECD_PORT
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
            or parsed.scheme not in ("http", "https")
        ):
            raise ValueError("OpenSandbox networking requires a direct, unmapped IP endpoint without routing headers")
        address = ipaddress.ip_address(parsed.hostname or "")
        if address.is_loopback or address.is_unspecified or address.is_multicast:
            raise ValueError("OpenSandbox networking requires a peer-reachable IP address")
        return str(address)

    async def set_hosts(self, handle: SandboxHandle, hosts: Mapping[str, str]) -> None:
        """Append validated peer aliases to the sandbox hosts file."""
        self.validate_networking()
        entries = []
        for name, address in hosts.items():
            _check_hostname(name)
            entries.append(shlex.quote(f"{ipaddress.ip_address(address)} {name}\n"))
        if entries:
            result = await self.exec(handle, "printf '%s' " + " ".join(entries) + " >> /etc/hosts", user="root")
            if result.return_code != 0:
                raise opensandbox_failure(
                    operation="set_hosts",
                    exit_code=result.return_code if result.error_type is None else None,
                    failure_kind=PROVIDER_SETUP_FAILED,
                    sandbox_id=handle.sandbox_id,
                    reason=f"Could not configure sandbox hosts for {handle.sandbox_id!r}: "
                    f"stdout={result.stdout!r}; stderr={result.stderr!r}",
                )

    def shared_volume_metadata(self) -> dict[str, str]:
        """Return placement metadata required by the configured shared storage."""
        if not self._shared_storage.host_path:
            raise NotImplementedError("OpenSandbox shared storage requires shared_storage.host_path")
        return dict(self._shared_storage.metadata)

    def shared_volume_options(self, source: str | None, target: str, *, read_only: bool = False) -> dict[str, Any]:
        """Mount a project directory, or the shared root for bootstrap when source is None."""
        self.shared_volume_metadata()
        base = self._shared_storage.host_path
        if not PurePosixPath(base).is_absolute():
            raise ValueError("Shared storage host_path must be absolute")
        if source is not None and (
            not source
            or not PurePosixPath(source).parts
            or PurePosixPath(source).is_absolute()
            or ".." in source.split("/")
            or "\\" in source
            or "\x00" in source
        ):
            raise ValueError("Shared storage source must be a safe project-relative path")
        if not PurePosixPath(target).is_absolute() or ".." in target.split("/") or "\x00" in target:
            raise ValueError("Shared storage target must be an absolute container path without traversal")
        name = "shared-" + hashlib.sha256(f"{source}:{target}".encode()).hexdigest()[:16]
        return {
            "volumes": [
                {
                    "name": name,
                    "host": {"path": base},
                    **({"subPath": str(PurePosixPath(source))} if source is not None else {}),
                    "mountPath": target,
                    "readOnly": read_only,
                }
            ]
        }

    def _resolve_extensions(self, extensions: Mapping[str, str]) -> dict[str, str]:
        """Add the configured default image pull policy to SDK create extensions."""
        resolved = dict(extensions)
        if self._create.image_pull_policy is None:
            return resolved

        image_pull_policy = (
            resolved.get(IMAGE_PULL_POLICY_EXTENSION_KEY)
            or resolved.get(IMAGE_PULL_POLICY_ANNOTATION_EXTENSION_KEY)
            or self._create.image_pull_policy
        )
        image_pull_policy = validate_image_pull_policy(image_pull_policy)
        resolved.setdefault(IMAGE_PULL_POLICY_EXTENSION_KEY, image_pull_policy)
        resolved.setdefault(IMAGE_PULL_POLICY_ANNOTATION_EXTENSION_KEY, image_pull_policy)
        return resolved

    def _resolve_network_policy(self, policy: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Return the effective egress policy: the sandbox's own when set, else the one ``create.network_rule`` gives.

        ``inherit`` gives none. The default rule needs no declared enforcement: it is sent to every deployment.
        """
        if policy is not None:
            return copy.deepcopy(dict(policy))
        if self._create.network_rule == "inherit":
            return None
        return allowlist_policy(default_network_hosts(self._create.network_rule, self._create.allowed_hosts))

    def _connection_config(
        self,
        request_timeout_s: int | float | None = None,
    ) -> Any:
        _, ConnectionConfig, _, _, _ = _require_opensandbox_sdk()
        kwargs: dict[str, Any] = {}
        if self._connection.domain is not None:
            # OpenSandbox SDK 0.1.15 appends ``/v1`` directly. Normalizing here
            # prevents a configured trailing slash from producing ``//v1``.
            kwargs["domain"] = self._connection.domain.rstrip("/")
        if self._connection.api_key is not None:
            kwargs["api_key"] = self._connection.api_key
        if self._connection.protocol is not None:
            kwargs["protocol"] = self._connection.protocol
        if request_timeout_s is None:
            request_timeout_s = self._connection.request_timeout_s
        if request_timeout_s is not None:
            kwargs["request_timeout"] = timedelta(seconds=request_timeout_s)
        if self._connection.use_server_proxy:
            kwargs["use_server_proxy"] = True
            # The SDK's execd-facing clients (health ping, commands, files)
            # send only ConnectionConfig.headers — api_key alone never reaches
            # proxied /proxy/* routes, so servers that enforce auth there 401
            # every health ping and create times out at ready_timeout. Inject
            # the key only in proxy mode: a direct sandbox endpoint runs
            # untrusted code and must never see it.
            if self._connection.api_key is not None:
                kwargs["headers"] = {"OPEN-SANDBOX-API-KEY": self._connection.api_key}
        if (
            self._connection.transport_backend == "aiohttp"
            or self._connection.keepalive_expiry_s is not None
            or self._connection.disable_connection_pooling
            or self._tls is not True
        ):
            kwargs["transport"] = self._get_transport()
        return ConnectionConfig(**kwargs)

    def _get_transport(self) -> Any:
        """Return the provider-owned shared transport, building it on first use."""
        if self._transport is None:
            from nemo_gym.sandbox.providers.opensandbox._http_transport import OpenSandboxHttpTransport

            self._transport = OpenSandboxHttpTransport(self._build_transport())
        return self._transport

    def _build_transport(self) -> Any:
        """Use Gym's global HTTP pool, or the explicitly selected legacy backend."""
        if self._connection.transport_backend == "aiohttp":
            from nemo_gym.sandbox.providers._http_transport import GymAiohttpTransport

            return GymAiohttpTransport(verify=self._tls, raise_on_rate_limit=True)

        import httpx

        max_keepalive = (
            0 if self._connection.disable_connection_pooling else self._connection.max_keepalive_connections
        )
        limits = httpx.Limits(
            max_connections=self._connection.max_connections,
            max_keepalive_connections=max_keepalive,
            keepalive_expiry=self._connection.keepalive_expiry_s,
        )
        return httpx.AsyncHTTPTransport(verify=self._tls, limits=limits, retries=self._connection.connect_retries)

    async def _retire_closed_pty_sessions(self) -> None:
        """Release sessions that ended on their own; their aiohttp client is
        only freed by ``close()``. Called from create/attach so the tracking
        set cannot grow without bound."""
        for stale in [s for s in self._pty_sessions if s.closed]:
            try:
                # Release only: a pump can end because another client took the
                # session over, and an owned close() would DELETE the session
                # that client is still using. Ended-by-exit sessions lose their
                # server-side record with the sandbox instead.
                stale._owned = False
                await stale.close()
            except Exception:
                LOGGER.warning(
                    "Failed to close ended PTY session %r", getattr(stale, "session_id", "?"), exc_info=True
                )
            self._pty_sessions.discard(stale)

    async def aclose(self) -> None:
        """Close provider-owned resources."""
        for sandbox_id in list(self._renewals):
            await self._stop_renewal(sandbox_id)
        if self._abandoned_creates:
            _, pending = await asyncio.wait(self._abandoned_creates, timeout=self._operations.close_timeout_s)
            if pending:
                LOGGER.warning(
                    "Cancelling %d abandoned OpenSandbox creates the server has not answered; "
                    "their sandboxes may run until their TTL",
                    len(pending),
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
        # PTY sessions hold their own aiohttp clients, which the shared httpx
        # transport below does not cover.
        for session in list(self._pty_sessions):
            try:
                await session.close()
            except Exception:
                LOGGER.warning(
                    "Failed to close PTY session %r during aclose", getattr(session, "session_id", "?"), exc_info=True
                )
        self._pty_sessions.clear()
        transport, self._transport = self._transport, None
        if transport is not None:
            await transport.aclose()

    # -- checkpoint polling scopes ------------------------------------------------------------------------------

    @contextmanager
    def checkpoint_exec_polling(self, handle: SandboxHandle) -> Iterator[None]:
        """Wake the background command polls of this sandbox and poll at least every
        ``operations.checkpoint_background_poll_interval_s`` until the scope exits.

        For a harness being stopped or paused for a checkpoint, so its command is seen to end promptly. A sidecar is
        a sandbox of its own here, so the scope also covers the sandbox's sidecars, for a service stopped with it.
        """
        sandbox_ids = [
            handle.sandbox_id,
            *(sidecar.sandbox_id for sidecar in self._sidecars.get(handle.sandbox_id, {}).values()),
        ]
        for sandbox_id in sandbox_ids:
            self._checkpoint_poll_scopes[sandbox_id] = self._checkpoint_poll_scopes.get(sandbox_id, 0) + 1
            self._wake_command_polls(sandbox_id)
        try:
            yield
        finally:
            for sandbox_id in sandbox_ids:
                self._leave_scope(self._checkpoint_poll_scopes, sandbox_id)
                self._wake_command_polls(sandbox_id)

    @contextmanager
    def parked_exec_polling(self, handle: SandboxHandle) -> Iterator[None]:
        """Hold the background command polls of this sandbox, without asking it, until the scope exits.

        For a harness launch paused for a checkpoint: the sandbox is being snapshotted and may not answer for a
        while. A status request that fails after the scope opened is asked again once it exits, with a fresh retry
        allowance. A park does not extend a command's time limit: a command whose client wait (its timeout plus
        ``operations.command_timeout_headroom_s``) runs out while parked fails then, with its outcome unknown. Do
        not wait inside the scope for a command of this sandbox: its polls are held too.
        """
        sandbox_id = handle.sandbox_id
        self._parked_poll_scopes[sandbox_id] = self._parked_poll_scopes.get(sandbox_id, 0) + 1
        for poll in self._command_polls.get(sandbox_id, ()):
            poll.parked = True
        try:
            yield
        finally:
            self._leave_scope(self._parked_poll_scopes, sandbox_id)
            self._wake_command_polls(sandbox_id)

    @staticmethod
    def _leave_scope(scopes: dict[str, int], sandbox_id: str) -> None:
        remaining = scopes[sandbox_id] - 1
        if remaining:
            scopes[sandbox_id] = remaining
        else:
            del scopes[sandbox_id]

    def _wake_command_polls(self, sandbox_id: str) -> None:
        for poll in self._command_polls.get(sandbox_id, ()):
            poll.wakeup.set()

    async def _wait_command_poll(self, poll: _BackgroundCommandPoll, *, interval_s: float) -> None:
        """Wait for the next poll or a scope change, including a wakeup delivered before this call."""
        if poll.wakeup.is_set():
            poll.wakeup.clear()
            return
        # A timeout around the wait, not a sleep raced against it: this runs for every poll of every command, and
        # two helper tasks per poll add up.
        try:
            async with asyncio.timeout(interval_s):
                await poll.wakeup.wait()
        except TimeoutError:
            pass
        finally:
            poll.wakeup.clear()

    async def _wait_while_parked(
        self, sandbox_id: str, poll: _BackgroundCommandPoll, *, deadline: float | None
    ) -> None:
        """Hold a command's poll while a parked scope is open on its sandbox, but not past the command's
        ``deadline`` (the event loop's time): a park does not suspend the command's own time limit."""
        loop = asyncio.get_running_loop()
        while sandbox_id in self._parked_poll_scopes:
            interval_s = self._operations.background_poll_interval_s
            if deadline is not None:
                remaining_s = deadline - loop.time()
                if remaining_s <= 0:
                    return
                interval_s = min(interval_s, remaining_s)
            await self._wait_command_poll(poll, interval_s=interval_s)

    # -- snapshots ----------------------------------------------------------------------------------------------

    async def snapshot(self, handle: SandboxHandle, *, name: str | None = None) -> str:
        """Start a snapshot of a running sandbox and return its id at once.

        Creation is asynchronous on the server: the snapshot can create sandboxes only once
        :meth:`wait_snapshot_ready` returns. The sandbox keeps running either way. Not retried: a repeated request
        could leave a second snapshot nobody knows the id of.
        """
        info = await self._await_sdk_call(
            handle.raw.create_snapshot(name),
            operation="create_snapshot",
            sandbox_id=handle.sandbox_id,
            timeout_s=self._connection.request_timeout_s,
        )
        snapshot_id = getattr(info, "id", None)
        if not snapshot_id:
            raise RuntimeError(
                f"OpenSandbox create_snapshot returned no snapshot id for sandbox {handle.sandbox_id!r}"
            )
        return str(snapshot_id)

    async def wait_snapshot_ready(self, snapshot_id: str) -> None:
        """Poll the management API until the snapshot is ``Ready``, within ``operations.snapshot_timeout_s``.

        A snapshot that fails, reports no state, or is not ready in time raises ``SandboxSnapshotFailedError``.
        Transient answers are waited out within the timeout: 429, 5xx, connection errors and a reply cut off
        mid-body at any time, and a 404 before the first successful lookup for
        ``operations.snapshot_lookup_grace_s`` (the API can answer 404 for a snapshot it has only just created).
        A 404 past that grace, or once the snapshot was found, raises ``SandboxSnapshotNotFoundError`` at once, and
        any other answer ``SandboxSnapshotError``.
        """
        import aiohttp

        timeout_s = self._operations.snapshot_timeout_s
        grace_s = self._operations.snapshot_lookup_grace_s
        poll_s = self._create.connect_poll_s
        loop = asyncio.get_running_loop()
        started = loop.time()
        found = False
        not_found = 0
        deadline = asyncio.timeout(timeout_s)
        path = f"/snapshots/{quote(snapshot_id, safe='')}"
        try:
            async with deadline:
                while True:
                    try:
                        status, payload, body = await self._management_request("GET", path)
                    except (aiohttp.ClientError, OSError, asyncio.TimeoutError, ConnectionError) as error:
                        LOGGER.warning("OpenSandbox snapshot %r lookup failed; retrying: %r", snapshot_id, error)
                        await asyncio.sleep(poll_s)
                        continue
                    if status == 404 and not found and loop.time() - started < grace_s:
                        not_found += 1
                        await asyncio.sleep(poll_s)
                        continue
                    if status == 429 or status >= 500:
                        LOGGER.warning("OpenSandbox snapshot %r lookup -> HTTP %d; retrying", snapshot_id, status)
                        await asyncio.sleep(poll_s)
                        continue
                    if status >= 400:
                        detail = ""
                        if status == 404 and not_found and not found:
                            detail = f" ({not_found + 1} lookups over {loop.time() - started:.1f}s)"
                        message = (
                            f"OpenSandbox snapshot {snapshot_id!r} lookup failed -> HTTP {status}{detail}"
                            f"{f': {body}' if body else ''}"
                        )
                        if status == 404:
                            raise SandboxSnapshotNotFoundError(message, snapshot_id=snapshot_id)
                        raise SandboxSnapshotError(message, snapshot_id=snapshot_id)
                    if not found and not_found:
                        LOGGER.warning(
                            "OpenSandbox snapshot %r appeared %.1fs into its wait; %d earlier lookups got 404",
                            snapshot_id,
                            loop.time() - started,
                            not_found,
                        )
                    found = True
                    state = _snapshot_state(payload)
                    if state == "ready":
                        return
                    if state in {"failed", "error"}:
                        reason = (payload.get("status") or {}).get("message") or state
                        raise SandboxSnapshotFailedError(
                            f"OpenSandbox snapshot {snapshot_id!r} failed: {reason}", snapshot_id=snapshot_id
                        )
                    if not state:
                        # Waiting on a record that reports no state would only end in the timeout.
                        raise SandboxSnapshotFailedError(
                            f"OpenSandbox snapshot {snapshot_id!r} lookup returned no state: {payload!r}",
                            snapshot_id=snapshot_id,
                        )
                    await asyncio.sleep(poll_s)
        except TimeoutError as error:
            if not deadline.expired():
                raise
            raise SandboxSnapshotFailedError(
                f"Timed out waiting for OpenSandbox snapshot {snapshot_id!r} to be ready after {timeout_s:g}s",
                snapshot_id=snapshot_id,
            ) from error

    async def delete_snapshot(self, snapshot_id: str) -> None:
        """Delete a snapshot over the management API; one the API confirms is already gone is not an error.

        A 404 to the delete is confirmed with a lookup of the same snapshot: only a 404 to both means it is gone.
        A lookup that still finds the snapshot makes the 404 a transient answer. Transient answers (429, 5xx,
        connection errors and that 404, for the delete or its confirming lookup) are retried
        ``operations.retries`` times with the operation backoff, one request per try. A snapshot still there after
        them, or any other answer, raises ``SandboxSnapshotError``; a 409 to the delete, which the API answers
        while something still uses the snapshot, raises ``SandboxSnapshotInUseError`` at once. The whole delete
        has ``operations.snapshot_delete_timeout_s``; one that is not done by then raises ``SandboxSnapshotError``.
        """
        budget_s = self._operations.snapshot_delete_timeout_s
        budget = asyncio.timeout(budget_s)
        try:
            async with budget:
                await self._delete_snapshot(snapshot_id)
        except TimeoutError as error:
            if not budget.expired():
                raise
            raise SandboxSnapshotError(
                f"OpenSandbox snapshot {snapshot_id!r} delete did not finish within {budget_s:g}s",
                snapshot_id=snapshot_id,
            ) from error

    async def _delete_snapshot(self, snapshot_id: str) -> None:
        import aiohttp

        path = f"/snapshots/{quote(snapshot_id, safe='')}"
        attempts = self._operations.retries + 1
        for attempt in range(1, attempts + 1):
            try:
                status, _, body = await self._management_request("DELETE", path)
                confirming = status == 404
                if confirming:
                    # A replica that has not seen the snapshot yet also answers 404, so ask whether it is gone.
                    status, _, body = await self._management_request("GET", path)
            except (aiohttp.ClientError, OSError, asyncio.TimeoutError, ConnectionError) as error:
                if attempt == attempts:
                    raise SandboxSnapshotError(
                        f"OpenSandbox snapshot {snapshot_id!r} delete failed: {error!r}", snapshot_id=snapshot_id
                    ) from error
            else:
                if confirming and status == 404:
                    return  # gone: the delete and the lookup both say so
                if confirming and status < 400:
                    failure = "delete answered 404 but the snapshot still exists"
                elif status < 400:
                    return
                elif confirming:
                    failure = f"delete answered 404 and its confirming lookup failed -> {_http_failure(status, body)}"
                else:
                    failure = f"delete failed -> {_http_failure(status, body)}"
                if not (status < 400 or status == 429 or status >= 500) or attempt == attempts:
                    error_type = (
                        SandboxSnapshotInUseError if status == 409 and not confirming else SandboxSnapshotError
                    )
                    raise error_type(f"OpenSandbox snapshot {snapshot_id!r} {failure}", snapshot_id=snapshot_id)
            await asyncio.sleep(
                min(self._operations.retry_delay_s * 2 ** (attempt - 1), self._operations.retry_max_delay_s)
            )

    async def list_snapshots(self, prefix: str) -> list[SandboxSnapshotInfo]:
        """Every snapshot whose name starts with ``prefix``.

        The management API's ``name`` query parameter matches a whole name, not a prefix, so this reads every page
        of the listing, other runs' snapshots included, and filters here. Pages are collected before the caller
        deletes anything, so its own deletes do not shift them. The listing is paged by offset, though, so a
        snapshot another run creates or deletes meanwhile can move one across a page boundary and out of this
        listing; a caller that sweeps leftovers finds it in its next listing. A page request is retried
        ``operations.retries`` times with the operation backoff for 429, 5xx, connection errors and a reply cut off
        mid-body, one request per try; a page that still fails, any other answer, or a malformed listing raises
        ``SandboxSnapshotError`` instead of returning a partial listing. So does a listing that is not complete
        within ``operations.snapshot_list_timeout_s``. A page without items ends the listing whatever it says of
        a next page; a page with items must say whether another follows.
        """
        budget_s = self._operations.snapshot_list_timeout_s
        budget = asyncio.timeout(budget_s)
        pages_read: list[int] = []
        try:
            async with budget:
                return await self._list_snapshots(prefix, pages_read)
        except TimeoutError as error:
            if not budget.expired():
                raise
            raise SandboxSnapshotError(
                f"OpenSandbox snapshot listing did not finish within {budget_s:g}s ({len(pages_read)} pages read)"
            ) from error

    async def _list_snapshots(self, prefix: str, pages_read: list[int]) -> list[SandboxSnapshotInfo]:
        found: list[SandboxSnapshotInfo] = []
        page = 1
        while True:
            payload = await self._management_get_page(page)
            items = payload.get("items")
            pagination = payload.get("pagination")
            if not isinstance(items, list) or not isinstance(pagination, dict):
                raise SandboxSnapshotError("OpenSandbox snapshot listing is missing items or pagination")
            for item in items:
                if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                    raise SandboxSnapshotError("OpenSandbox snapshot listing contains an item without an id")
                name = item.get("name")
                if isinstance(name, str) and name.startswith(prefix):
                    found.append(
                        SandboxSnapshotInfo(
                            snapshot_id=item["id"],
                            name=name,
                            state=_snapshot_state(item) or None,
                            sandbox_id=item.get("sandboxId"),
                        )
                    )
            pages_read.append(page)
            # An empty page is the end even if the server reports another: the loop must not outlive the store.
            if not items:
                return found
            has_next_page = pagination.get("hasNextPage")
            if not isinstance(has_next_page, bool):
                # Taking a missing or mistyped flag for "no more pages" would return a partial listing.
                raise SandboxSnapshotError(
                    f"OpenSandbox snapshot listing page {page} does not say whether another page follows"
                )
            if not has_next_page:
                return found
            page += 1

    async def create_from_snapshot(self, snapshot_id: str, spec: SandboxSpec) -> SandboxHandle:
        """Create a sandbox from a snapshot: OpenSandbox takes ``snapshot_id`` in place of the image.

        Raises ``SandboxSnapshotNotFoundError`` when the server answers that it has no such snapshot: with its
        ``SNAPSHOT::NOT_FOUND`` code, or with a bare HTTP 404, which is what the service sends for a create from a
        snapshot it has deleted. A 404 with any other error code keeps its own type: it is about something else,
        such as the new sandbox being gone by the time its endpoint is looked up. A snapshot whose delete was only
        just accepted can still create a sandbox for a short while.
        """
        fork = replace(spec, image=None, provider_options={**spec.provider_options, "snapshot_id": snapshot_id})
        try:
            return await self.create(fork)
        except Exception as error:
            if _is_snapshot_not_found(error) or _is_http_not_found(error):
                raise SandboxSnapshotNotFoundError(
                    f"OpenSandbox has no snapshot {snapshot_id!r}: {error}", snapshot_id=snapshot_id
                ) from error
            raise

    async def _management_get_page(self, page: int) -> dict[str, Any]:
        import aiohttp

        attempts = self._operations.retries + 1
        params = {"page": str(page), "pageSize": str(SNAPSHOT_LIST_PAGE_SIZE)}
        for attempt in range(1, attempts + 1):
            try:
                status, payload, body = await self._management_request("GET", "/snapshots", params=params)
            except (aiohttp.ClientError, OSError, asyncio.TimeoutError, ConnectionError) as error:
                if attempt == attempts:
                    raise SandboxSnapshotError(f"OpenSandbox snapshot listing failed: {error!r}") from error
            else:
                if status < 400:
                    return payload
                if not (status == 429 or status >= 500) or attempt == attempts:
                    raise SandboxSnapshotError(f"OpenSandbox snapshot listing failed -> {_http_failure(status, body)}")
            await asyncio.sleep(
                min(self._operations.retry_delay_s * 2 ** (attempt - 1), self._operations.retry_max_delay_s)
            )
        raise SandboxSnapshotError("OpenSandbox snapshot listing retry loop did not run")

    async def _management_request(
        self, method: str, path: str, *, params: Mapping[str, str] | None = None
    ) -> tuple[int, dict[str, Any], str]:
        """One request to the server's management API over Gym's shared aiohttp client, which the SDK handle does
        not expose, within ``operations.snapshot_request_timeout_s``.

        Returns the HTTP status, the JSON object body (``{}`` for an error status or an empty body) and, for an
        error status, the start of the body's text (``""`` otherwise). The request is sent once: a transport
        failure, a reply cut off mid-body included, is raised for the caller's own retries.
        """
        import aiohttp

        from nemo_gym.client.http_client import request

        # The SDK's connection config resolves the server and the key, so these requests go where the SDK's own do:
        # a domain or key the Gym config leaves out comes from OPEN_SANDBOX_DOMAIN and OPEN_SANDBOX_API_KEY. Its
        # base URL ends in the API version, so ``path`` starts below it.
        connection = self._connection_config()
        api_key = connection.get_api_key()
        headers = {"OPEN-SANDBOX-API-KEY": api_key} if api_key else {}
        # Same certificate policy as the SDK transport and the PTY sockets (connection.tls_verify).
        tls: dict[str, Any] = {} if self._tls is True else {"ssl": self._tls}
        extra: dict[str, Any] = {"params": dict(params)} if params else {}
        response = await request(
            method,
            f"{connection.get_base_url()}{path}",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=self._operations.snapshot_request_timeout_s),
            _control=True,
            # The callers retry within their own budgets; the shared client's retries would multiply them.
            _max_num_tries=1,
            **tls,
            **extra,
        )
        async with response:
            if response.status >= 400:
                try:
                    body = await response.text(errors="replace")
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    body = ""  # the status alone decides what the caller does
                return response.status, {}, body.strip()[:MANAGEMENT_ERROR_BODY_CHARS]
            try:
                payload = await response.json(content_type=None)
            except (aiohttp.ContentTypeError, ValueError) as error:
                raise SandboxSnapshotError(
                    f"OpenSandbox management API answered {method} {path} with HTTP {response.status} and a body "
                    "that is not JSON"
                ) from error
            if payload is not None and not isinstance(payload, dict):
                raise SandboxSnapshotError(
                    f"OpenSandbox management API answered {method} {path} with HTTP {response.status} and a body "
                    f"that is not a JSON object: {payload!r}"
                )
            return response.status, payload or {}, ""

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        """Return a descriptor for reattaching to this sandbox by id.

        OpenSandbox sandboxes are reachable by id from any process that has the
        connection config, so the id alone is enough to reconnect and no sandbox
        server is needed to share one. ``scope`` is ignored: OpenSandbox has no
        lease concept of its own.
        """
        descriptor: dict[str, Any] = {"sandbox_id": handle.sandbox_id}
        if sidecars := self._sidecars.get(handle.sandbox_id):
            descriptor["sidecar_ids"] = {name: sidecar.sandbox_id for name, sidecar in sidecars.items()}
        return descriptor

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        """Rebuild a live handle from an OpenSandbox sandbox id via the SDK.

        Running sandboxes are health-checked unless the caller opts out. A
        paused sandbox has no exec daemon to check; resume rebuilds its
        endpoints and performs the health check instead.
        """
        Sandbox, _, _, _, _ = _require_opensandbox_sdk()
        sandbox_id = str(descriptor["sandbox_id"])
        timeout_s = self._create.connect_attempt_timeout_s
        # A cancelled SDK call skips its own transport cleanup; see resume().
        config = self._connection_config(request_timeout_s=timeout_s).with_transport_if_missing()
        sandbox = None
        try:
            async with asyncio.timeout(timeout_s):
                sandbox = await Sandbox.connect(
                    sandbox_id,
                    connection_config=config,
                    connect_timeout=timedelta(seconds=timeout_s),
                    skip_health_check=True,
                )
                handle = SandboxHandle(sandbox_id=str(sandbox.id), provider_name=self.name, raw=sandbox)
                if not self._create.skip_health_check and await self.status(handle) != SandboxStatus.PAUSED:
                    await sandbox.check_ready(
                        timedelta(seconds=timeout_s),
                        timedelta(seconds=self._create.connect_poll_s),
                    )
        except BaseException as error:
            if sandbox is None:
                await config.close_transport_if_owned()
            else:
                try:
                    await self._await_sdk_call(
                        sandbox.close(),
                        operation="close_after_connect_failure",
                        sandbox_id=sandbox_id,
                        timeout_s=self._operations.close_timeout_s,
                    )
                except Exception as e:
                    LOGGER.warning("Failed to close OpenSandbox handle after connect failure %r: %r", sandbox_id, e)
            if isinstance(error, Exception) and not isinstance(error, NgFailureEvent):
                raise opensandbox_failure(operation="connect", sandbox_id=sandbox_id, cause=error) from error
            raise
        sidecars: dict[str, SandboxHandle] = {}
        gone: set[str] = set()
        if sandbox_id not in self._sidecars:
            try:
                for name, sidecar_id in (descriptor.get("sidecar_ids") or {}).items():
                    try:
                        sidecars[name] = await self.connect({"sandbox_id": sidecar_id})
                    except NgFailureEvent as error:
                        if error.__cause__ is None or not _is_missing_sandbox_delete_error(error.__cause__):
                            raise
                        # A sidecar that no longer exists does not stop the connect, so a caller that reattaches
                        # only to stop the sandbox still can. Using that sidecar fails; see `_sidecar_handle`.
                        gone.add(name)
            except BaseException:
                # A sidecar that cannot be reached fails the connect. Release the local handles connected so far.
                await self._close_local_handles([handle, *sidecars.values()], operation="close_after_connect_failure")
                raise
        if gone:
            self._gone_sidecars[sandbox_id] = gone
        if sandbox_id in self._sidecars:
            # This provider created the sandbox, or another connect holds its sidecars (also one that finished while
            # this one connected its own): the connects share those handles.
            await self._close_local_handles(list(sidecars.values()), operation="close")
            if sandbox_id in self._connected_sidecars:
                self._connected_sidecars[sandbox_id] += 1
        elif sidecars:
            self._sidecars[sandbox_id] = sidecars
            self._connected_sidecars[sandbox_id] = 1
        return handle

    async def _close_local_handles(self, handles: list[SandboxHandle], *, operation: str) -> None:
        """Close the local SDK resources of these handles; the sandboxes keep running."""
        for handle in handles:
            with suppress(Exception):
                await self._await_sdk_call(
                    handle.raw.close(),
                    operation=operation,
                    sandbox_id=handle.sandbox_id,
                    timeout_s=self._operations.close_timeout_s,
                )

    async def disconnect_handle(self, handle: SandboxHandle) -> None:
        """Release the sidecar handles ``connect`` made for a borrowed sandbox once no other connect shares them.

        The sandboxes keep running.
        """
        shared_by = self._connected_sidecars.get(handle.sandbox_id)
        if shared_by is not None and shared_by > 1:
            self._connected_sidecars[handle.sandbox_id] = shared_by - 1
            return
        self._gone_sidecars.pop(handle.sandbox_id, None)
        if shared_by is None:
            return
        del self._connected_sidecars[handle.sandbox_id]
        await self._close_local_handles(list(self._sidecars.pop(handle.sandbox_id, {}).values()), operation="close")

    async def pause(self, handle: SandboxHandle) -> None:
        """Pause a sandbox and wait until it reports paused.

        Local PTY clients are detached first, while execd can still answer the
        close handshake; server sessions are never deleted, so they remain
        attachable if the pause request fails. After resume, the Kubernetes
        backend has replaced the runtime (open a new PTY); the Docker backend
        thawed it (re-attach by id).
        """
        # Bounded per session and outside the pause deadline.
        for session in [s for s in self._pty_sessions if s._sandbox_id == handle.sandbox_id]:
            try:
                session._owned = False
                await self._await_sdk_call(
                    session.close(),
                    operation="detach_pty",
                    sandbox_id=handle.sandbox_id,
                    timeout_s=self._operations.close_timeout_s,
                )
            except Exception:
                LOGGER.warning(
                    "Failed to detach PTY session %r before pausing sandbox %r",
                    getattr(session, "session_id", "?"),
                    handle.sandbox_id,
                    exc_info=True,
                )
            self._pty_sessions.discard(session)

        timeout_s = self._operations.pause_resume_timeout_s
        lifecycle_timeout = asyncio.timeout(timeout_s)
        try:
            async with lifecycle_timeout:
                await self._await_sdk_call(
                    handle.raw.pause(),
                    operation="pause",
                    sandbox_id=handle.sandbox_id,
                    timeout_s=self._connection.request_timeout_s,
                )
                while True:
                    status = await self.status(handle)
                    if status == SandboxStatus.PAUSED:
                        return
                    if status in {SandboxStatus.ERROR, SandboxStatus.STOPPED}:
                        raise opensandbox_failure(
                            operation="pause",
                            sandbox_id=handle.sandbox_id,
                            failure_kind=PROVIDER_UNAVAILABLE,
                            reason=f"OpenSandbox sandbox {handle.sandbox_id!r} entered {status.value} while pausing",
                        )
                    await asyncio.sleep(self._create.connect_poll_s)
        except TimeoutError as e:
            if not lifecycle_timeout.expired():
                raise opensandbox_failure(operation="pause", sandbox_id=handle.sandbox_id, cause=e) from e
            raise opensandbox_failure(
                operation="pause",
                sandbox_id=handle.sandbox_id,
                failure_kind=PROVIDER_IO_TIMEOUT,
                reason=f"Timed out waiting for OpenSandbox sandbox {handle.sandbox_id!r} to pause after {timeout_s:g}s",
            ) from e

        except Exception as error:
            if isinstance(error, NgFailureEvent):
                raise
            raise opensandbox_failure(operation="pause", sandbox_id=handle.sandbox_id, cause=error) from error

    async def resume(self, handle: SandboxHandle) -> None:
        """Resume a paused sandbox and rebuild its SDK clients and endpoints.

        One ``pause_resume_timeout_s`` deadline covers the request, endpoint
        rebuild and readiness check. On timeout the server-side state is
        unknown: reconnect and check ``status()`` before retrying. See
        ``pause()`` for what happens to PTY sessions.
        """
        Sandbox, _, _, _, _ = _require_opensandbox_sdk()
        timeout_s = self._operations.pause_resume_timeout_s
        # Hold the config: cancellation skips the SDK's own cleanup, which would
        # leak an SDK-owned default transport. Closing our shared one is a no-op.
        config = self._connection_config().with_transport_if_missing()
        lifecycle_timeout = asyncio.timeout(timeout_s)
        try:
            async with lifecycle_timeout:
                resumed = await Sandbox.resume(
                    handle.sandbox_id,
                    connection_config=config,
                    resume_timeout=timedelta(seconds=timeout_s),
                    health_check_polling_interval=timedelta(seconds=self._create.connect_poll_s),
                    skip_health_check=self._create.skip_health_check,
                )
        except BaseException as e:
            await config.close_transport_if_owned()
            if isinstance(e, TimeoutError) and lifecycle_timeout.expired():
                raise opensandbox_failure(
                    operation="resume",
                    sandbox_id=handle.sandbox_id,
                    failure_kind=PROVIDER_IO_TIMEOUT,
                    reason=f"Timed out waiting for OpenSandbox sandbox {handle.sandbox_id!r} to resume after {timeout_s:g}s; "
                    "reconnect and check status() before retrying",
                ) from e
            if isinstance(e, Exception) and not isinstance(e, NgFailureEvent):
                raise opensandbox_failure(operation="resume", sandbox_id=handle.sandbox_id, cause=e) from e
            raise

        # New handle first, so a cancellation during the best-effort close
        # cannot lose a completed resume.
        old_raw, handle.raw = handle.raw, resumed
        try:
            await self._await_sdk_call(
                old_raw.close(),
                operation="close_pre_resume_handle",
                sandbox_id=handle.sandbox_id,
                timeout_s=self._operations.close_timeout_s,
            )
        except Exception as e:
            LOGGER.warning("Failed to close pre-resume OpenSandbox handle %r: %r", handle.sandbox_id, e)
        # A resume can give the sandbox a fresh runtime, without the hosts entries written at create.
        if self._networking.enabled and (sidecars := self._sidecars.get(handle.sandbox_id)):
            await self.set_hosts(
                handle, {name: await self.network_address(sidecar) for name, sidecar in sidecars.items()}
            )

    async def _await_sdk_call(
        self,
        awaitable: Any,
        *,
        operation: str,
        sandbox_id: str | None,
        timeout_s: float | None,
    ) -> Any:
        if timeout_s is None:
            return await awaitable

        timer = asyncio.timeout(timeout_s)
        try:
            async with timer:
                return await awaitable
        except TimeoutError as e:
            if not timer.expired():
                raise
            raise TimeoutError(
                f"Timed out during OpenSandbox {operation} after {timeout_s:g}s; sandbox_id={sandbox_id!r}"
            ) from e

    async def _await_sdk_operation(
        self,
        operation_factory: Callable[[], Awaitable[Any]],
        *,
        operation: str,
        sandbox_id: str | None,
        timeout_s: float | None,
        retries: int | None = None,
        # The default classifier treats per-call timeouts as terminal, which is
        # right for mutating calls but wrong for short idempotent polls; those
        # callers pass their own predicate.
        is_retryable: Callable[[BaseException], bool] | None = None,
        replay_safe: bool = False,
    ) -> Any:
        renewal = self._renewals.get(sandbox_id) if sandbox_id is not None else None
        if renewal is not None and renewal.done() and not renewal.cancelled():
            error = renewal.exception()
            if error is not None:
                raise opensandbox_failure(
                    operation="lifetime renewal",
                    sandbox_id=sandbox_id,
                    cause=error,
                    failure_kind=PROVIDER_UNAVAILABLE,
                    reason="Sandbox lifetime renewal failed before provider operation",
                ) from error
        AsyncRetrying, retry_if_exception, stop_after_attempt, wait_random_exponential = _require_tenacity()
        retry_count = self._operations.retries if retries is None else retries
        max_attempts = retry_count + 1

        def _before_sleep(retry_state: Any) -> None:
            _log_operation_retry(retry_state, operation=operation, sandbox_id=sandbox_id)

        def retry_allowed(error: BaseException) -> bool:
            return (
                isinstance(error, NgFailureEvent)
                and (replay_safe or error.failure_kind != PROVIDER_IO_TIMEOUT)
                and (is_retryable is None or is_retryable(error.__cause__ or error))
                and failure_outcome_policy(
                    error,
                    config=self._operations.outcome_policy,
                    classification=self._operations.outcome_policy.classification,
                )
                == OutcomeAction.RETRY
            )

        backoff = wait_random_exponential(
            multiplier=self._operations.retry_delay_s, max=self._operations.retry_max_delay_s
        )
        retry_policy = AsyncRetrying(
            retry=retry_if_exception(retry_allowed),
            stop=stop_after_attempt(max_attempts),
            wait=lambda state: _retry_delay(
                state.outcome.exception(), fallback=backoff(state), max_delay_s=self._operations.retry_max_delay_s
            ),
            before_sleep=_before_sleep,
            reraise=True,
        )
        async for attempt in retry_policy:
            with attempt:
                try:
                    return await self._await_sdk_call(
                        operation_factory(),
                        operation=operation,
                        sandbox_id=sandbox_id,
                        timeout_s=timeout_s,
                    )
                except Exception as error:
                    if isinstance(error, NgFailureEvent):
                        failure = error
                    else:
                        failure = opensandbox_failure(operation=operation, sandbox_id=sandbox_id, cause=error)
                    observe_failure(failure)
                    if failure is error:
                        raise
                    raise failure from error

        raise RuntimeError("OpenSandbox SDK operation retry loop did not run")

    async def _submit_command(
        self,
        operation_factory: Callable[[], Awaitable[Any]],
        *,
        operation: str,
        sandbox_id: str,
        timeout_s: float | None,
        retries: int,
    ) -> Any:
        """Submit once unless the request never left the client.

        Neither a 502 nor a timeout proves non-delivery, and command retry settings cannot
        override that: the provider has no idempotency key or authoritative non-delivery
        receipt. A connection that never opened is that receipt, so such a failure, and only
        such a failure, is sent again within ``operations.retries``.
        """
        renewal = self._renewals.get(sandbox_id)
        if renewal is not None and renewal.done() and not renewal.cancelled():
            error = renewal.exception()
            if error is not None:
                raise opensandbox_failure(
                    operation="lifetime renewal",
                    sandbox_id=sandbox_id,
                    cause=error,
                    failure_kind=PROVIDER_UNAVAILABLE,
                    reason="Sandbox lifetime renewal failed before command submission",
                ) from error
        return await self._await_sdk_operation(
            operation_factory,
            operation=operation,
            sandbox_id=sandbox_id,
            timeout_s=timeout_s,
            retries=self._operations.retries,
            is_retryable=_request_was_not_sent,
            replay_safe=True,
        )

    async def _run_setup_commands(self, handle: SandboxHandle) -> None:
        for command in self._setup.commands:
            result = await self._exec_setup_command(handle, command)
            if result.return_code != 0:
                raise opensandbox_failure(
                    operation="setup",
                    exit_code=result.return_code if result.error_type is None else None,
                    sandbox_id=handle.sandbox_id,
                    failure_kind=PROVIDER_SETUP_FAILED,
                    reason=f"Sandbox {handle.sandbox_id!r} setup command failed (exit {result.return_code}): "
                    f"{command}\n{(result.stderr or result.stdout or '')[-500:]}",
                )

    async def _create_workdir(self, handle: SandboxHandle, workdir: str | None) -> None:
        """Create ``SandboxSpec.workdir`` when the image lacks it, as Docker creates a missing ``-w`` directory.

        execd refuses a command whose working directory does not exist (HTTP 400), and every ``AsyncSandbox`` exec
        that names no ``cwd`` runs in this one. It is created from ``/`` like a ``setup.commands`` entry: as root, or
        as the image's own user where the sandbox cannot switch, and that user owns it.
        """
        if not workdir or workdir == "/":
            return
        result = await self._exec_setup_command(handle, f"mkdir -p {shlex.quote(workdir)}", cwd="/")
        if result.error_type is not None or result.return_code != 0:
            raise opensandbox_failure(
                operation="create working directory",
                exit_code=result.return_code if result.error_type is None else None,
                sandbox_id=handle.sandbox_id,
                failure_kind=PROVIDER_SETUP_FAILED,
                reason=f"Sandbox {handle.sandbox_id!r} cannot create its working directory {workdir!r} "
                f"(exit {result.return_code}, {result.error_type or 'no error type'}): "
                f"{(result.stderr or result.stdout or '')[-500:]}",
            )

    async def _exec_setup_command(
        self, handle: SandboxHandle, command: str, *, cwd: str | None = None
    ) -> SandboxExecResult:
        """One ``setup.commands`` entry as root, or as the image's own user when the sandbox cannot switch
        identity.

        An image with a non-root ``USER`` on a cell that drops ``CAP_SETUID`` refuses the switch before the command
        runs (``nemo_gym.sandbox.transfer.exec_as_root`` degrades the same way), so a command written to no-op where
        it does not apply gets to no-op, and one that needs root there fails on its own result, as before.
        """
        result = await self.exec(handle, command, cwd=cwd, user="root", timeout_s=self._setup.timeout_s)
        if result.error_type != "user_switch_unavailable":
            return result
        LOGGER.debug(
            "Sandbox %r cannot switch to root; running setup command as the image's user: %s",
            handle.sandbox_id,
            command.strip().splitlines()[0][:80] if command.strip() else command,
        )
        return await self.exec(handle, command, cwd=cwd, timeout_s=self._setup.timeout_s)

    async def _verify_created_handle(self, handle: SandboxHandle) -> None:
        if self._probe.command is None:
            return

        loop = asyncio.get_running_loop()
        deadline_s = self._probe.deadline_s or float(self._probe.timeout_s)
        deadline = loop.time() + deadline_s
        successful_probes = 0
        attempt_number = 0
        last_exception: BaseException | None = None

        while successful_probes < self._probe.stable_count:
            remaining_s = deadline - loop.time()
            if remaining_s <= 0:
                error = opensandbox_failure(
                    operation="create_probe",
                    sandbox_id=handle.sandbox_id,
                    failure_kind=PROVIDER_NOT_READY,
                    reason="OpenSandbox sandbox failed create probe command before "
                    "the startup deadline; "
                    f"sandbox_id={handle.sandbox_id!r}, "
                    f"command={self._probe.command!r}, "
                    f"successful_probes={successful_probes}/{self._probe.stable_count}, "
                    f"attempts={attempt_number}, deadline_s={deadline_s:g}",
                )
                raise error from last_exception

            attempt_number += 1
            if self._probe.deadline_s is None:
                command_timeout_s = float(self._probe.timeout_s)
            else:
                command_timeout_s = min(float(self._probe.timeout_s), remaining_s)
            try:
                result = await asyncio.wait_for(
                    self._exec(
                        handle,
                        self._probe.command,
                        timeout_s=command_timeout_s,
                        user=self._probe.user,
                    ),
                    timeout=command_timeout_s,
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                last_exception = (
                    e
                    if isinstance(e, NgFailureEvent)
                    else opensandbox_failure(operation="create_probe", sandbox_id=handle.sandbox_id, cause=e)
                )
                observe_failure(last_exception)
                successful_probes = 0
                sleep_s = min(self._create.connect_poll_s, max(deadline - loop.time(), 0.0))
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
                continue

            stdout = result.stdout or ""
            expected = self._probe.expected_stdout
            if result.return_code != 0 or (expected is not None and expected not in stdout):
                last_exception = opensandbox_failure(
                    operation="create_probe",
                    sandbox_id=handle.sandbox_id,
                    exit_code=result.return_code if result.error_type is None else None,
                    failure_kind=PROVIDER_NOT_READY,
                    reason="OpenSandbox sandbox create probe command returned an "
                    f"unexpected result; sandbox_id={handle.sandbox_id!r}, "
                    f"return_code={result.return_code}, expected_stdout={expected!r}, "
                    f"stdout={stdout[:200]!r}, stderr={(result.stderr or '')[:200]!r}, "
                    f"probe={successful_probes + 1}/{self._probe.stable_count}",
                )
                observe_failure(last_exception)
                successful_probes = 0
                sleep_s = min(self._create.connect_poll_s, max(deadline - loop.time(), 0.0))
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
                continue

            successful_probes += 1
            if successful_probes < self._probe.stable_count and self._probe.stable_delay_s:
                await asyncio.sleep(self._probe.stable_delay_s)

    async def _cleanup_failed_create_handle(self, handle: SandboxHandle) -> None:
        try:
            await self.close(handle)
        except Exception as e:
            LOGGER.warning(
                "Failed to clean up OpenSandbox sandbox after create probe failure; sandbox_id=%s; error=%r",
                handle.sandbox_id,
                e,
            )

    async def _connect_after_create(self, handle: SandboxHandle, spec: SandboxSpec) -> SandboxHandle:
        """Reconnect after SDK create so follow-up calls use a fresh SDK handle."""
        timeout_s = spec.ready_timeout_s
        if timeout_s is None:
            timeout_s = self._create.timeout_s
        if timeout_s is None:
            timeout_s = self._create.connect_attempt_timeout_s

        Sandbox, _, _, _, _ = _require_opensandbox_sdk()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(timeout_s)
        last_exception: BaseException | None = None

        while True:
            remaining_s = deadline - loop.time()
            if remaining_s <= 0:
                error = opensandbox_failure(
                    operation="connect_after_create",
                    sandbox_id=handle.sandbox_id,
                    failure_kind=PROVIDER_CREATE_TIMEOUT,
                    reason="Timed out connecting to OpenSandbox sandbox after SDK create; "
                    f"sandbox_id={handle.sandbox_id!r}, timeout_s={timeout_s:g}",
                )
                raise error from last_exception

            attempt_timeout_s = min(self._create.connect_attempt_timeout_s, remaining_s)
            try:
                sandbox = await asyncio.wait_for(
                    Sandbox.connect(
                        handle.sandbox_id,
                        connection_config=self._connection_config(),
                        connect_timeout=timedelta(seconds=attempt_timeout_s),
                        skip_health_check=self._create.skip_health_check,
                    ),
                    timeout=attempt_timeout_s,
                )
                return SandboxHandle(sandbox_id=str(sandbox.id), provider_name=self.name, raw=sandbox)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                last_exception = (
                    e
                    if isinstance(e, NgFailureEvent)
                    else opensandbox_failure(operation="connect_after_create", sandbox_id=handle.sandbox_id, cause=e)
                )
                observe_failure(last_exception)
                if not _is_retryable_create_error(last_exception, config=self._create.outcome_policy):
                    if last_exception is e:
                        raise
                    raise last_exception from e
                sleep_s = min(
                    max(
                        self._create.connect_poll_s,
                        _retry_delay(
                            last_exception,
                            fallback=self._create.connect_poll_s,
                            max_delay_s=self._create.retry_max_delay_s,
                        ),
                    ),
                    max(deadline - loop.time(), 0.0),
                )
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)

    async def endpoint(
        self,
        handle: SandboxHandle,
        port: int,
    ) -> SandboxEndpoint:
        """Resolve one client-reachable direct or server-proxied service URL."""

        get_endpoint = getattr(handle.raw, "get_endpoint", None)
        if get_endpoint is None:
            raise NotImplementedError(
                "The installed opensandbox SDK does not expose Sandbox.get_endpoint; "
                "sandbox service endpoints require opensandbox>=0.1.15"
            )
        resolved = await self._await_sdk_operation(
            lambda: get_endpoint(port),
            operation="get_endpoint",
            sandbox_id=handle.sandbox_id,
            timeout_s=(
                float(self._connection.request_timeout_s) if self._connection.request_timeout_s is not None else None
            ),
            replay_safe=True,
        )
        endpoint_url = str(getattr(resolved, "endpoint", "") or "")
        if not endpoint_url:
            raise opensandbox_failure(
                operation="endpoint",
                failure_kind=PROVIDER_PROTOCOL_ERROR,
                sandbox_id=handle.sandbox_id,
                reason=f"OpenSandbox returned an empty endpoint for sandbox {handle.sandbox_id!r} port {port}",
            )
        if "://" not in endpoint_url:
            # Use the SDK handle's effective configuration so environment-
            # resolved domains and protocols match the lifecycle request.
            scheme = urlsplit(handle.raw.connection_config.get_base_url()).scheme or "http"
            endpoint_url = f"{scheme}://{endpoint_url.lstrip('/')}"
        connection_config = getattr(handle.raw, "connection_config", None)
        headers = dict(getattr(connection_config, "headers", None) or {})
        # Match the SDK's service adapters: connection-wide headers apply to
        # every request, while endpoint-specific routing or auth headers win.
        # The upstream proxy-auth fix adds the management API key to
        # ConnectionConfig.headers only in server-proxy mode, so direct
        # sandbox endpoints never receive it.
        headers.update(getattr(resolved, "headers", None) or {})
        return SandboxEndpoint(endpoint=endpoint_url, headers=headers)

    def _start_renewal(
        self, handle: SandboxHandle, ttl_s: int | float, *, lifetime_s: int | float | None, created_at: float
    ) -> None:
        """Renew the sandbox's TTL every ``renew_interval_s`` (jittered by up to 10% earlier) until cancelled.

        The sandbox's TTL has been running since ``created_at`` (the event loop's time when the SDK create
        request was sent, which is when the server starts it), so the first renewal comes that much sooner, and at
        once if more than one interval has passed.

        Without a lease every renewal sets the TTL to ``ttl_s`` again, and one that fails after its retries, or
        that finds the sandbox gone, ends the loop and fails the sandbox's later operations. With a lease
        (``renew_ttl_s``) every renewal sets it to the lease, never past ``lifetime_s`` (the spec's ``ttl_s``) from
        creation; a renewal that fails is logged and tried again within what is left of the TTL the service last
        accepted (see ``_renewal_retry_delay``), and one that finds the sandbox gone (stopped or deleted elsewhere)
        ends the loop quietly.
        """
        interval_s = self._create.renew_interval_s
        lease = self._create.renew_ttl_s is not None
        loop = asyncio.get_running_loop()
        lifetime_end = None if lifetime_s is None else created_at + lifetime_s
        timeout_s = self._create.renew_timeout_s or self._connection.request_timeout_s or 60
        spent_s = loop.time() - created_at

        async def renew() -> None:
            # Only the first wait is shortened by what the create spent since its request was sent.
            already_waited_s = spent_s
            # When the TTL the service last accepted runs out; a failed renewal is retried before then.
            expires_at = created_at + ttl_s
            retry_s: float | None = None
            while True:
                # Jittered downward only: a renewal later than the interval could miss a TTL just above it.
                wait_s = max(0.0, interval_s * random.uniform(0.9, 1.0) - already_waited_s)
                await asyncio.sleep(wait_s if retry_s is None else min(wait_s, retry_s))
                already_waited_s = 0.0
                retry_s = None
                duration = ttl_s
                if lifetime_end is not None:
                    duration = min(duration, lifetime_end - loop.time())
                    if duration <= 0:
                        return  # the spec's lifetime is over; the service ends the sandbox at its current TTL
                try:
                    await self._await_sdk_operation(
                        lambda: handle.raw.renew(timedelta(seconds=duration)),
                        operation="renew",
                        sandbox_id=handle.sandbox_id,
                        timeout_s=timeout_s,
                    )
                    expires_at = loop.time() + duration
                except Exception as error:
                    if not lease:
                        raise
                    if _is_missing_sandbox_delete_error(error):
                        LOGGER.info("OpenSandbox sandbox %r is gone; stopping its renewal", handle.sandbox_id)
                        return
                    retry_s = _renewal_retry_delay(
                        expires_at - loop.time(), interval_s=interval_s, timeout_s=timeout_s
                    )
                    LOGGER.warning(
                        "OpenSandbox lifetime renewal failed for sandbox %r; retrying in at most %gs: %r",
                        handle.sandbox_id,
                        retry_s,
                        error,
                    )

        def report_failure(task: asyncio.Task[None]) -> None:
            if not task.cancelled() and (error := task.exception()) is not None:
                LOGGER.error("OpenSandbox lifetime renewal failed for sandbox %r: %r", handle.sandbox_id, error)

        task = asyncio.create_task(renew(), name=f"opensandbox-renew-{handle.sandbox_id}")
        task.add_done_callback(report_failure)
        self._renewals[handle.sandbox_id] = task

    async def _stop_renewal(self, sandbox_id: str) -> BaseException | None:
        task = self._renewals.pop(sandbox_id, None)
        if task is None:
            return None
        task.cancel()
        result = (await asyncio.gather(task, return_exceptions=True))[0]
        return result if isinstance(result, Exception) else None

    async def _create_once(self, spec: SandboxSpec, *, sidecar: bool = False) -> SandboxHandle:
        """Create a sandbox through ``opensandbox.Sandbox.create``.

        A ``sidecar`` gets none of the deployment's setup (``setup.env``, ``setup.commands``, the create probe):
        that is written for task images and runs a shell, which a service image may lack.
        """
        # A lease caps the spec's TTL; the renewals then keep the sandbox alive up to the spec's lifetime.
        ttl_s = spec.ttl_s
        if self._create.renew_ttl_s is not None:
            ttl_s = self._create.renew_ttl_s if spec.ttl_s is None else min(spec.ttl_s, self._create.renew_ttl_s)
        elif self._create.renew_interval_s is not None and (
            spec.ttl_s is None or self._create.renew_interval_s >= spec.ttl_s
        ):
            raise ValueError("create.renew_interval_s requires a longer, explicit sandbox ttl_s")
        Sandbox, _, _, _, _ = _require_opensandbox_sdk()
        options = OpenSandboxProviderOptions.from_mapping(spec.provider_options)

        timeout_s, request_timeout_s = self._create_budget(spec)
        # One key per attempt: a request that times out never learns its sandbox id, and this is how the
        # orphan it may have left pending is found and deleted.
        attempt_key = f"{self._attribution.key_prefix}{CREATE_ATTEMPT_KEY}"
        metadata = {**spec.metadata, attempt_key: uuid.uuid4().hex}

        kwargs: dict[str, Any] = {
            "env": {**({} if sidecar else self._setup.env), **(spec.env or {})} or None,
            "metadata": metadata,
            "resource": _resource_map(spec.resources),
            "extensions": self._resolve_extensions(options.extensions),
            "connection_config": self._connection_config(request_timeout_s=request_timeout_s),
        }
        if options.resource_requests == "limits":
            # Match the SDK's defaults when a service has no explicit resources.
            kwargs["resource"] = kwargs["resource"] or _resource_map(SDK_DEFAULT_RESOURCE_LIMITS)
            kwargs["resource_requests"] = dict(kwargs["resource"])
        elif options.resource_requests is not None:
            # A spec without resources gets the SDK's default limits, so the requests are held to those.
            limits = spec.resources if kwargs["resource"] else SDK_DEFAULT_RESOURCE_LIMITS
            requests, clamped = clamp_resource_requests(options.resource_requests, limits)
            for key, (request, limit) in clamped.items():
                LOGGER.warning(
                    "OpenSandbox resource request %s=%s exceeds the sandbox's limit %s%s; clamping the request to "
                    "the limit (Kubernetes never schedules a pod whose request exceeds its limit); image=%r",
                    key,
                    request,
                    limit,
                    "" if kwargs["resource"] else " (the SDK's default, as the sandbox declares no resources)",
                    spec.image,
                )
            kwargs["resource_requests"] = _resource_map(SandboxResources.from_mapping(requests))
        if spec.image is not None:
            image, auth = self._images.resolve(spec.image)
            kwargs["image"] = _to_image_spec(image, options.image_auth or auth)
        if options.snapshot_id is not None:
            kwargs["snapshot_id"] = options.snapshot_id
        if ttl_s is not None:
            kwargs["timeout"] = timedelta(seconds=ttl_s)
        if spec.ready_timeout_s is not None:
            kwargs["ready_timeout"] = timedelta(seconds=spec.ready_timeout_s)
        if spec.entrypoint is not None:
            kwargs["entrypoint"] = spec.entrypoint
        elif options.snapshot_id is None:
            # A snapshot restores its own entrypoint; any other sandbox would get the SDK's ``tail -f /dev/null``.
            kwargs["entrypoint"] = list(DEFAULT_KEEPALIVE_ENTRYPOINT)
        if options.platform is not None:
            kwargs["platform"] = _to_platform_spec(options.platform)
        network_policy = options.network_policy if sidecar else self._resolve_network_policy(options.network_policy)
        if network_policy is not None:
            kwargs["network_policy"] = _to_network_policy(network_policy)
        if options.volumes:
            kwargs["volumes"] = _to_volumes(list(options.volumes))
        if self._create.skip_health_check:
            kwargs["skip_health_check"] = True
        elif options.skip_health_check is not None:
            kwargs["skip_health_check"] = options.skip_health_check

        if is_span_group_enabled(GymSpanGroup.SANDBOX):
            from opentelemetry.trace import get_current_span

            from nemo_gym.sandbox.providers.opensandbox.resource_telemetry import resource_amounts
            from nemo_gym.sandbox.resource_telemetry import amount_attributes
            from nemo_gym.telemetry._fallbacks import safe_set_span_attributes

            submitted = {}
            for kind, resource_map in (
                ("limits", kwargs["resource"]),
                ("requests", kwargs.get("resource_requests", {})),
            ):
                submitted.update(amount_attributes(resource_amounts(resource_map), f"submitted.{kind}."))
            safe_set_span_attributes(get_current_span(), submitted)

        sandbox_id: str | None = None
        sandbox: Any | None = None
        # The server starts the sandbox's TTL when it receives the create request and answers once the sandbox is
        # ready, so the TTL is already running while the request is open (placement, image pull) and while the
        # sandbox is reconnected, probed and set up below.
        created_at = asyncio.get_running_loop().time()
        request_bound_s = SDK_DEFAULT_REQUEST_TIMEOUT_S if request_timeout_s is None else float(request_timeout_s)
        lookup_at_s = self._open_create_lookup_at(request_bound_s, ttl_s=ttl_s, timeout_s=timeout_s)
        # Whether the service held this attempt's sandbox shortly before the request's timeout; None if not looked up.
        held: bool | None = None
        # The attempt key finds a sandbox the server has already recorded, not one it records after
        # the lookup, so an abandoned request is cancelled only once that sweep deleted its sandbox;
        # otherwise it is left to finish and the sandbox it names deleted. Once the id is known, the
        # SDK cleans up on failure.
        create = asyncio.ensure_future(Sandbox.create(**kwargs))
        try:
            try:
                if lookup_at_s is not None:
                    await asyncio.wait([create], timeout=lookup_at_s)
                    if not create.done():
                        held = await self._attempt_held(metadata, attempt_key)
                elapsed_s = asyncio.get_running_loop().time() - created_at
                sandbox = await asyncio.wait_for(
                    asyncio.shield(create), timeout=None if timeout_s is None else timeout_s - elapsed_s
                )
            except BaseException:
                self._reap_abandoned_create(create)
                raise
            if sandbox is None:
                raise opensandbox_failure(
                    operation="create_once",
                    failure_kind=PROVIDER_PROTOCOL_ERROR,
                    reason="OpenSandbox SDK create returned no sandbox handle",
                )
            sandbox_id = str(sandbox.id)
        except TimeoutError as e:
            await self._raise_timed_out_create(e, spec, metadata, attempt_key, f"after {timeout_s:g}s", create)
        except asyncio.CancelledError:
            # A caller's deadline (the environment server's seed timeout) or shutdown while the create
            # request was still open: the SDK never learned the id of the sandbox it may have left behind.
            if sandbox is None and await asyncio.shield(self._reap_orphaned_create(metadata, attempt_key)):
                create.cancel()
            raise
        except Exception as e:
            if sidecar and (exited := _CONTAINER_EXITED.search(str(e))):
                # The sidecar's image or entrypoint is at fault, for example an image without the shell that the
                # keep-alive entrypoint or the deployment's own bootstrap runs. Another attempt would end the same.
                raise opensandbox_failure(
                    operation="create sidecar",
                    failure_kind=PROVIDER_SETUP_FAILED,
                    cause=e,
                    reason=f"The sidecar's container exited at start with code {exited['exit']}: image "
                    f"{spec.image!r} cannot run its entrypoint {kwargs.get('entrypoint')!r} on this deployment",
                ) from e
            if sandbox is not None or not _is_request_timeout(e):
                raise
            # The SDK's own request timeout fired before the attempt budget: the same open request, the same
            # sandbox it may have left behind without telling the client its id.
            await self._raise_timed_out_create(
                e,
                spec,
                metadata,
                attempt_key,
                f"at the SDK's request timeout of {request_bound_s:g}s ({e})",
                held=held if _is_create_request_timeout(e) else None,
            )
        if sandbox_id is None:
            raise opensandbox_failure(
                operation="create_once",
                failure_kind=PROVIDER_PROTOCOL_ERROR,
                reason="OpenSandbox SDK create returned no sandbox handle",
            )
        created_handle = SandboxHandle(
            sandbox_id=sandbox_id,
            provider_name=self.name,
            raw=sandbox,
        )
        handle = created_handle
        try:
            if self._create.skip_health_check:
                handle = await self._connect_after_create(created_handle, spec)
            if not sidecar:
                await self._verify_created_handle(handle)
                await self._run_setup_commands(handle)
                await self._create_workdir(handle, spec.workdir)
        except BaseException:
            # Also on cancellation (a caller's timeout, shutdown): otherwise the pod lives to its TTL.
            # The shield lets the cleanup finish even if this task is cancelled again meanwhile.
            await asyncio.shield(self._cleanup_failed_create_handle(created_handle))
            raise
        if self._create.renew_ttl_s is not None:
            # A spec lifetime within the lease needs no renewal: the sandbox ends at its own TTL.
            if spec.ttl_s is None or spec.ttl_s > self._create.renew_ttl_s:
                self._start_renewal(handle, self._create.renew_ttl_s, lifetime_s=spec.ttl_s, created_at=created_at)
        elif self._create.renew_interval_s is not None:
            self._start_renewal(handle, spec.ttl_s, lifetime_s=None, created_at=created_at)
        return handle

    def _reap_abandoned_create(self, create: asyncio.Future[Any]) -> None:
        async def reap() -> None:
            try:
                sandbox = await create
            except BaseException:
                return
            handle = SandboxHandle(sandbox_id=str(sandbox.id), provider_name=self.name, raw=sandbox)
            LOGGER.warning("Deleting OpenSandbox sandbox %s made by an abandoned create", handle.sandbox_id)
            await self._cleanup_failed_create_handle(handle)

        task = asyncio.create_task(reap())
        self._abandoned_creates.add(task)
        task.add_done_callback(self._abandoned_creates.discard)

    def _create_budget(self, spec: SandboxSpec) -> tuple[float | None, int | float | None]:
        """The per-attempt budget and the SDK request timeout for one create of ``spec``.

        The create request blocks until the pod is allocated, so a configured request timeout
        (``create.request_timeout_s``, else ``connection.request_timeout_s``) is capped at the spec's ready
        timeout: an unschedulable pod then fails within one ready timeout instead of the full request
        timeout. When none is configured the SDK's own default stays, as the connection config the create
        is given lives on the handle for the sandbox's life.

        The SDK's readiness wait starts only once the request returns, so the attempt budget must hold the
        request bound plus ``ready_timeout_s``. A configured ``create.timeout_s`` is respected as is (a
        warning names it when it is below that sum); otherwise the budget is that sum plus a slack.
        """
        request_timeout_s: int | float | None = self._create.request_timeout_s
        if request_timeout_s is None:
            request_timeout_s = self._connection.request_timeout_s
        if request_timeout_s is not None and spec.ready_timeout_s is not None:
            request_timeout_s = min(request_timeout_s, spec.ready_timeout_s)
        timeout_s = self._create.timeout_s
        if spec.ready_timeout_s is None:
            if timeout_s is None and self._connection.request_timeout_s is not None:
                timeout_s = float(self._connection.request_timeout_s)
            return timeout_s, request_timeout_s
        request_bound_s = SDK_DEFAULT_REQUEST_TIMEOUT_S if request_timeout_s is None else float(request_timeout_s)
        needed_s = request_bound_s + float(spec.ready_timeout_s)
        if timeout_s is None:
            return needed_s + CREATE_BUDGET_SLACK_S, request_timeout_s
        key = (float(timeout_s), request_bound_s, float(spec.ready_timeout_s))
        if timeout_s < needed_s and key not in _BUDGET_WARNINGS:
            _BUDGET_WARNINGS.add(key)
            LOGGER.warning(
                "create.timeout_s=%g is below the create request bound of %gs plus the spec's ready_timeout_s of "
                "%gs: a sandbox the SDK would still have reported ready within its budgets is given up on as "
                "timed out. Raise create.timeout_s to at least %g or leave it unset; image=%r",
                timeout_s,
                request_bound_s,
                spec.ready_timeout_s,
                needed_s,
                spec.image,
            )
        return timeout_s, request_timeout_s

    async def _raise_timed_out_create(
        self,
        cause: BaseException,
        spec: SandboxSpec,
        metadata: dict[str, str],
        attempt_key: str,
        how: str,
        request: asyncio.Future[Any] | None = None,
        *,
        held: bool | None = None,
    ) -> NoReturn:
        """Reap what a timed-out create left behind and raise the error that describes it.

        Report provider_create_pending only for an observed Pending sandbox; otherwise report
        provider_create_timeout. The create policy chooses retry, with fail_fast_on_pending
        preventing another attempt for a Pending sandbox when configured. ``held`` is what the lookup shortly before
        the create request's own timeout found: ``False``, with no sandbox found now either, counts the attempt toward
        ``create.fail_fast_after_unrecorded_creates``; ``None`` (another timeout, or no lookup) never counts.
        ``request`` is the create request if still open; it is cancelled once its sandbox is deleted.
        """
        orphans = await asyncio.shield(self._reap_orphaned_create(metadata, attempt_key))
        unrecorded = held is False and orphans == []
        orphans = orphans or []
        if orphans and request is not None:
            request.cancel()
        pending = [o for o in orphans if str(o.get("state") or "").upper() in PENDING_SANDBOX_STATES]
        if pending:
            orphan = pending[0]
            raise opensandbox_failure(
                operation="create",
                sandbox_id=orphan["id"],
                failure_kind=PROVIDER_CREATE_PENDING,
                reason=f"OpenSandbox sandbox {orphan['id']} was still {orphan['state']} when the create timed out {how} "
                f"(reason={orphan.get('reason')!r}, message={orphan.get('message')!r}); image={spec.image!r}, "
                f"ready_timeout_s={spec.ready_timeout_s!r}. The sandbox was deleted. "
                "Pending alone does not distinguish resource limits, capacity shortage, or an image still starting.",
            ) from cause
        failure = opensandbox_failure(
            operation="create",
            failure_kind=PROVIDER_CREATE_TIMEOUT,
            reason=f"Timed out creating OpenSandbox sandbox {how}; image={spec.image!r}, ready_timeout_s={spec.ready_timeout_s!r}",
        )
        if unrecorded:
            self._count_unrecorded_create(failure)
        raise failure from cause

    def _open_create_lookup_at(
        self, request_bound_s: float, *, ttl_s: int | float | None, timeout_s: float | None
    ) -> float | None:
        """When, into a still-open create request, its attempt is looked up; ``None`` when its timeout cannot count.

        Only the create request's own timeout counts toward ``create.fail_fast_after_unrecorded_creates``, so nothing
        is looked up with the limit off or an attempt budget that ends the wait first. A sandbox whose TTL ends within
        the request may be gone from both lookups, so its attempt never counts either.
        """
        lookup_at_s = request_bound_s - min(OPEN_CREATE_LOOKUP_LEAD_S, request_bound_s / 2)
        if (
            self._create.fail_fast_after_unrecorded_creates == 0
            or (ttl_s is not None and ttl_s <= request_bound_s)
            or (timeout_s is not None and timeout_s <= lookup_at_s)
        ):
            return None
        return lookup_at_s

    async def _attempt_held(self, metadata: dict[str, str], attempt_key: str) -> bool | None:
        """Whether the service holds a sandbox for this create attempt now; ``None`` if the lookup failed."""
        scope = self._attempt_scope(metadata, attempt_key)
        try:
            AdapterFactory, _ = _require_opensandbox_lifecycle_sdk()
            service = AdapterFactory(self._connection_config()).create_sandbox_service()
            found = await asyncio.wait_for(
                self._sandboxes_of_attempt(service, scope, attempt_key), timeout=ORPHAN_REAP_TIMEOUT_S
            )
        except Exception as e:
            LOGGER.warning("Could not look up an open OpenSandbox create request; scope=%s; error=%r", scope, e)
            return None
        return bool(found)

    def _attempt_scope(self, metadata: dict[str, str], attempt_key: str) -> dict[str, str]:
        keys = (f"{self._attribution.key_prefix}{RUN_KEY}", attempt_key)
        return {key: metadata[key] for key in keys if key in metadata}

    async def _reap_orphaned_create(self, metadata: dict[str, str], attempt_key: str) -> list[dict[str, Any]] | None:
        """Find and delete the sandbox a timed-out create request left behind; return what was found.

        The request never returned, so the client holds no sandbox id: the sandbox is found through the
        run's attribution metadata and this attempt's unique key. Each match is deleted and described
        (``id``, ``state``, ``reason``, ``message``) so the caller can tell a pod that never left
        ``PENDING`` from one that was merely slow. Failures are logged, never raised: the create's own
        timeout error is the one the caller must see. ``None`` means the lookup or a delete failed, so what the
        service holds is unknown.
        """
        scope = self._attempt_scope(metadata, attempt_key)
        try:
            return await asyncio.wait_for(
                self._delete_sandboxes_by_metadata(scope, attempt_key), timeout=ORPHAN_REAP_TIMEOUT_S
            )
        except Exception as e:
            if not isinstance(e, NgFailureEvent):
                observe_failure(opensandbox_failure(operation="reap_orphaned_create", cause=e))
            LOGGER.warning(
                "Could not reap the sandbox left by a timed-out OpenSandbox create; scope=%s; error=%r", scope, e
            )
            return None

    async def _delete_sandboxes_by_metadata(self, scope: dict[str, str], attempt_key: str) -> list[dict[str, Any]]:
        AdapterFactory, _ = _require_opensandbox_lifecycle_sdk()
        service = AdapterFactory(self._connection_config()).create_sandbox_service()
        found = await self._sandboxes_of_attempt(service, scope, attempt_key)
        for orphan in found:
            await self._kill_with_retry(lambda: service.kill_sandbox(orphan["id"]), sandbox_id=orphan["id"])
            LOGGER.warning(
                "Deleted OpenSandbox sandbox %s left by a timed-out create; state=%s, reason=%s, message=%s",
                orphan["id"],
                orphan["state"],
                orphan["reason"],
                orphan["message"],
            )
        return found

    async def _sandboxes_of_attempt(
        self, service: Any, scope: dict[str, str], attempt_key: str
    ) -> list[dict[str, Any]]:
        """The sandboxes the service holds for one create attempt, as ``id``, ``state``, ``reason`` and ``message``.

        Finding one starts the deployment's count of unrecorded create requests over: the service records creates.
        """
        _, SandboxFilter = _require_opensandbox_lifecycle_sdk()
        found: list[dict[str, Any]] = []
        page = 1
        while True:
            listed = await self._await_sdk_operation(
                lambda: service.list_sandboxes(SandboxFilter(metadata=scope, page=page, page_size=100)),
                operation="list_sandboxes",
                sandbox_id=None,
                timeout_s=self._connection.request_timeout_s,
                replay_safe=True,
            )
            for info in listed.sandbox_infos:
                # The server-side metadata filter is advisory; never delete a sandbox this attempt did not make.
                if (info.metadata or {}).get(attempt_key) != scope.get(attempt_key):
                    continue
                status = getattr(info, "status", None)
                found.append(
                    {
                        "id": str(info.id),
                        "state": getattr(status, "state", None),
                        "reason": getattr(status, "reason", None),
                        "message": getattr(status, "message", None),
                    }
                )
            if not listed.pagination.has_next_page:
                break
            page += 1
        if found:
            _UNRECORDED_CREATES.pop(self._deployment(), None)
        return found

    def _deployment(self) -> tuple[str, str]:
        """The service create requests go to, as the SDK resolves it: an unset domain is OPEN_SANDBOX_DOMAIN's."""
        domain = self._connection.domain or os.environ.get("OPEN_SANDBOX_DOMAIN", "localhost:8080")
        return self._connection.protocol or "http", domain.rstrip("/")

    def _count_unrecorded_create(self, failure: NgFailureEvent) -> None:
        self._unrecorded_attempts.add(failure.event_id)
        deployment = self._deployment()
        count = _UNRECORDED_CREATES[deployment] = _UNRECORDED_CREATES.get(deployment, 0) + 1
        if count == self._create.fail_fast_after_unrecorded_creates:
            LOGGER.warning(
                "OpenSandbox at %s recorded no sandbox for %d timed-out create requests since it last recorded one: "
                "a create whose request it holds nothing for is reported at once instead of retried "
                "(create.fail_fast_after_unrecorded_creates=%d)",
                deployment[1],
                count,
                count,
            )

    def _fails_fast(self, failure: NgFailureEvent) -> bool:
        """Whether ``failure`` is reported at once: the service held no sandbox for its attempt, and the deployment
        reached ``create.fail_fast_after_unrecorded_creates``."""
        limit = self._create.fail_fast_after_unrecorded_creates
        unrecorded = _UNRECORDED_CREATES.get(self._deployment(), 0)
        return failure.event_id in self._unrecorded_attempts and 0 < limit <= unrecorded

    def _retryable(self, failure: BaseException) -> bool:
        if isinstance(failure, NgFailureEvent) and failure.failure_kind == PROVIDER_CREATE_UNRECORDED:
            return False  # reported at once, whatever create.outcome_policy says
        return _is_retryable_create_error(
            failure, config=self._create.outcome_policy, fail_fast_on_pending=self._create.fail_fast_on_pending
        )

    def _not_retried(self, failure: NgFailureEvent) -> NgFailureEvent:
        """The failure that reports ``failure`` at once, because the deployment takes no create requests up."""
        return opensandbox_failure(
            operation="create",
            failure_kind=PROVIDER_CREATE_UNRECORDED,
            cause=failure,
            reason=f"OpenSandbox at {self._deployment()[1]} recorded no sandbox for "
            f"{_UNRECORDED_CREATES.get(self._deployment(), 0)} timed-out create requests since it last recorded one, "
            "so this create is not retried (create.fail_fast_after_unrecorded_creates="
            f"{self._create.fail_fast_after_unrecorded_creates}); its last attempt: {failure.failure_reason}",
        )

    async def _create_with_retries(self, spec: SandboxSpec, *, sidecar: bool = False) -> SandboxHandle:
        AsyncRetrying, retry_if_exception, stop_after_attempt, wait_random_exponential = _require_tenacity()
        backoff = wait_random_exponential(multiplier=self._create.retry_delay_s, max=self._create.retry_max_delay_s)
        retry_policy = AsyncRetrying(
            retry=retry_if_exception(self._retryable),
            stop=stop_after_attempt(self._create.retries + 1),
            wait=lambda state: _retry_delay(
                state.outcome.exception(), fallback=backoff(state), max_delay_s=self._create.retry_max_delay_s
            ),
            before_sleep=_log_create_retry,
            reraise=True,
        )
        failure: NgFailureEvent | None = None
        async for attempt in retry_policy:
            with attempt:
                if failure is not None and self._fails_fast(failure):
                    # The deployment began failing fast while this create waited to retry.
                    raise self._not_retried(failure) from failure
                try:
                    handle = await (self._create_once(spec, sidecar=True) if sidecar else self._create_once(spec))
                except (ValueError, NotImplementedError, ImportError):
                    # Invalid local configuration is rejected before a provider operation.
                    raise
                except Exception as error:
                    failure = (
                        error
                        if isinstance(error, NgFailureEvent)
                        else opensandbox_failure(operation="create", cause=error)
                    )
                    observe_failure(failure)
                    if self._fails_fast(failure) and self._retryable(failure):
                        raise self._not_retried(failure) from failure
                    if failure is error:
                        raise
                    raise failure from error
                _UNRECORDED_CREATES.pop(self._deployment(), None)
                return handle

        raise RuntimeError("OpenSandbox create retry loop did not run")

    def validate_sidecar(self, sidecar: SandboxSidecarSpec, *, main_has_network_policy: bool) -> None:
        """Check a group member and its exposed ports before allocating any containers."""
        OpenSandboxProviderOptions.from_mapping(sidecar.provider_options)
        # The name is the sidecar's label value, and its hostname in the main sandbox.
        _check_hostname(sidecar.name)
        if len(sidecar.name) > 63:
            raise ValueError(f"Sandbox sidecar name {sidecar.name!r} is longer than 63 characters")
        if not sidecar.ports:
            return
        if not self._networking.enabled:
            raise ValueError(
                f"Sidecar {sidecar.name!r} names ports the sandbox may reach, which needs networking.enabled=true"
            )
        if control := sorted(CONTROL_PORTS.intersection(sidecar.ports)):
            raise ValueError(f"Sidecar {sidecar.name!r} cannot offer the sandbox control ports {control}")
        if main_has_network_policy and not self._networking.rule_ports_enforced:
            raise ValueError(
                f"Sidecar {sidecar.name!r} names ports a sandbox with a network policy may reach. An allow rule "
                "limited to those ports needs an egress layer that applies a rule's ports; set "
                "networking.rule_ports_enforced=true where the deployment does. Without it the rule would open "
                "every port of the sidecar, its exec daemon included."
            )
        if main_has_network_policy and not _sdk_keeps_rule_ports():
            raise ValueError(
                f"Sidecar {sidecar.name!r} names ports a sandbox with a network policy may reach, but the "
                "installed opensandbox SDK drops a network rule's ports, so the rule would open every port of "
                "the sidecar; upgrade the SDK."
            )

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        """Create one sandbox through the configured OpenSandbox path.

        Job attribution keys (``team`` / ``user`` / ``workload`` / ``run``) are merged into the
        spec's metadata (explicit spec keys win) so every sandbox is attributable via its labels.
        """
        spec = replace(spec, metadata={**self._attribution.metadata(), **spec.metadata})
        if not spec.sidecars:
            return await self._create_with_retries(_normalize_spec(spec))
        # A sidecar is a sandbox of its own, from its own image. One placement group keeps it on the main sandbox's
        # cell, where the two reach each other by IP. It gets its own provider options, none of the main sandbox's
        # (mounts, a snapshot).
        group = spec.metadata.get(PLACEMENT_GROUP_KEY) or f"sidecars-{uuid.uuid4().hex}"
        spec = replace(spec, metadata={**spec.metadata, PLACEMENT_GROUP_KEY: group})
        main_options = OpenSandboxProviderOptions.from_mapping(spec.provider_options)
        policy = self._resolve_network_policy(main_options.network_policy)
        for sidecar in spec.sidecars:
            self.validate_sidecar(sidecar, main_has_network_policy=policy is not None)
        # A sidecar is no task sandbox: it carries the labels that attribute and place it, not what grants the main
        # sandbox shared storage, and one that names it.
        sidecar_metadata = {
            key: value for key, value in spec.metadata.items() if key not in self._shared_storage.metadata
        }
        sidecars: dict[str, SandboxHandle] = {}
        handle: SandboxHandle | None = None
        try:
            for sidecar in spec.sidecars:
                options = dict(sidecar.provider_options)
                if options.get("network_policy") is None and policy is not None:
                    # Each container reaches only what it was granted: the main sandbox's grants are not the
                    # sidecar's, so a sidecar that names no policy reaches nothing.
                    options["network_policy"] = copy.deepcopy(DEFAULT_NETWORK_POLICY)
                sidecar_spec = SandboxSpec(
                    image=sidecar.image,
                    env=sidecar.env,
                    resources=sidecar.resources,
                    entrypoint=sidecar.entrypoint,
                    ttl_s=spec.ttl_s,
                    ready_timeout_s=spec.ready_timeout_s,
                    metadata={**sidecar_metadata, f"{self._attribution.key_prefix}{SIDECAR_KEY}": sidecar.name},
                    provider_options=options,
                )
                sidecars[sidecar.name] = await self._create_with_retries(_normalize_spec(sidecar_spec), sidecar=True)
            ready_timeout_s = spec.ready_timeout_s or DEFAULT_SIDECAR_READY_TIMEOUT_S
            # Only an entrypoint starts a service at create. A sidecar that names ports without one idles until its
            # owner starts the service in it, after the create returns, so there is nothing to wait for yet.
            await asyncio.gather(
                *(
                    self._wait_for_sidecar_ports(sidecar.name, sidecars[sidecar.name], sidecar.ports, ready_timeout_s)
                    for sidecar in spec.sidecars
                    if sidecar.entrypoint is not None
                )
            )
            addresses: dict[str, str] = {}
            if self._networking.enabled:
                for name, sidecar_handle in sidecars.items():
                    try:
                        addresses[name] = await self.network_address(sidecar_handle)
                    except ValueError as error:
                        # A sidecar the main sandbox cannot reach is not ready: the attempt fails on the
                        # infrastructure, like a sidecar that does not start.
                        raise opensandbox_failure(
                            operation="sidecar network address",
                            failure_kind=PROVIDER_SETUP_FAILED,
                            sandbox_id=sidecar_handle.sandbox_id,
                            cause=error,
                            reason=f"Sidecar {name!r} has no address its sandbox can reach: {error}",
                        ) from error
            if policy is not None and addresses:
                # The sidecars start first, so the main sandbox is created with their addresses in its policy:
                # one rule per sidecar it may reach, for that sidecar's ports only. These rules lead, so no rule of
                # the task's own denies them.
                allowed = [
                    {"action": "allow", "target": addresses[sidecar.name], "ports": list(sidecar.ports)}
                    for sidecar in spec.sidecars
                    if sidecar.ports
                ]
                policy = {**policy, "egress": [*allowed, *(policy.get("egress") or ())]}
                spec = replace(spec, provider_options={**spec.provider_options, "network_policy": policy})
            handle = await self._create_with_retries(_normalize_spec(spec))
            for sidecar_handle in sidecars.values():
                await self._restart_sidecar_ttl(sidecar_handle, spec)
            if addresses:
                # The main sandbox resolves each sidecar by its name.
                await self.set_hosts(handle, addresses)
        except BaseException:
            # Also on cancellation; the shield lets the cleanup finish, as for a failed create.
            started = [*sidecars.values(), *([handle] if handle else [])]
            await asyncio.shield(asyncio.gather(*map(self._cleanup_failed_create_handle, started)))
            raise
        self._sidecars[handle.sandbox_id] = sidecars
        return handle

    async def _wait_for_sidecar_ports(
        self, name: str, handle: SandboxHandle, ports: Sequence[int], timeout_s: float
    ) -> None:
        """Wait until the sidecar's service answers on each of ``ports``, or fail the create as a setup failure.

        Each port is asked over HTTP through the sidecar's own endpoint, the way the SDK reaches its exec daemon, so
        nothing runs in the sidecar's image. Any answer of the service counts, whatever its status. ``timeout_s``
        bounds the whole wait, a request in flight included: a service that never finishes its answer does not
        hold the create.
        """
        waiting = list(ports)
        try:
            async with asyncio.timeout(timeout_s):
                while True:
                    waiting = [port for port in waiting if not await self._sidecar_port_answers(handle, port)]
                    if not waiting:
                        return
                    await asyncio.sleep(SIDECAR_PORT_POLL_INTERVAL_S)
        except TimeoutError:
            raise opensandbox_failure(
                operation="sidecar ready",
                sandbox_id=handle.sandbox_id,
                failure_kind=PROVIDER_SETUP_FAILED,
                reason=f"Sidecar {name!r} did not answer on port(s) {waiting} within {timeout_s:g}s",
            ) from None

    async def _sidecar_port_answers(self, handle: SandboxHandle, port: int) -> bool:
        """Whether a service in the sandbox answers an HTTP request on ``port``."""
        from opensandbox.adapters.factory import AdapterFactory

        try:
            endpoint = await handle.raw.get_endpoint(port)
            # The SDK's health client for the port carries the connection's transport, headers and timeouts.
            health = AdapterFactory(self._connection_config().with_transport_if_missing()).create_health_service(
                endpoint
            )
            http = (await health._get_client()).get_async_httpx_client()
            head = b""
            async with http.stream("GET", "/ping") as response:
                # Only a server error can be the management API's own, and the start of its body tells; the rest
                # of an answer is not read, so one that never ends does not hold the wait.
                if response.status_code < 500:
                    return True
                async for chunk in response.aiter_bytes():
                    head += chunk
                    if len(head) >= SIDECAR_ANSWER_READ_BYTES:
                        break
        except Exception as error:
            LOGGER.debug("OpenSandbox sidecar %r does not answer on port %d yet: %r", handle.sandbox_id, port, error)
            return False
        return BACKEND_CONNECTION_FAILED_CODE.encode() not in head

    async def _restart_sidecar_ttl(self, sidecar: SandboxHandle, spec: SandboxSpec) -> None:
        """Start a sidecar's TTL again once its main sandbox exists, so the sidecar does not end before it."""
        if spec.ttl_s is None:
            return
        lease_s = self._create.renew_ttl_s
        ttl_s = spec.ttl_s if lease_s is None else min(spec.ttl_s, lease_s)
        await self._await_sdk_operation(
            lambda: sidecar.raw.renew(timedelta(seconds=ttl_s)),
            operation="renew",
            sandbox_id=sidecar.sandbox_id,
            timeout_s=self._create.renew_timeout_s or self._connection.request_timeout_s or 60,
        )
        if lease_s is not None and spec.ttl_s > lease_s:
            # The lease's renewals count the spec's lifetime from now on, as the main sandbox's do from its create.
            await self._stop_renewal(sidecar.sandbox_id)
            self._start_renewal(sidecar, lease_s, lifetime_s=spec.ttl_s, created_at=asyncio.get_running_loop().time())

    async def resource_sample(self, handle: SandboxHandle) -> dict[str, str | int | float | bool]:
        """Read execd's existing snapshot; preserve its timestamp and measurement names."""
        from nemo_gym.sandbox.resource_telemetry import PREFIX

        sample = await handle.raw.get_metrics()
        return {
            PREFIX + "sample.source": "execd/metrics",
            PREFIX + "sample.timestamp_ms": sample.timestamp,
            PREFIX + "sample.cpu_count": sample.cpu_count,
            PREFIX + "sample.cpu_used_percentage": sample.cpu_used_percentage,
            PREFIX + "sample.memory_total_mib": sample.memory_total_in_mib,
            PREFIX + "sample.memory_used_mib": sample.memory_used_in_mib,
        }

    async def resource_allocation(self, handle: SandboxHandle) -> ResourceAllocation:
        """Read effective requests and limits from the deployment's inspection endpoint."""
        from urllib.parse import quote

        import aiohttp

        from nemo_gym.client.http_client import request
        from nemo_gym.sandbox.providers.opensandbox.resource_telemetry import parse_allocation

        connection = self._connection_config()
        headers = dict(connection.headers)
        if connection.get_api_key():
            headers["OPEN-SANDBOX-API-KEY"] = connection.get_api_key()
        response = await request(
            "GET",
            f"{connection.get_base_url()}/sandboxes/{quote(handle.sandbox_id, safe='')}/diagnostics/inspect",
            headers=headers,
            ssl=self._tls,
            timeout=aiohttp.ClientTimeout(total=2),
            _max_num_tries=1,
        )
        try:
            response.raise_for_status()
            try:
                await response.content.readexactly(65537)
            except asyncio.IncompleteReadError as exc:
                body = exc.partial
            else:
                raise ValueError("Inspection response exceeded 64 KiB")
            # Keep credentials and query parameters out of exported identity.
            url = urlsplit(connection.get_base_url())
            authority = url.netloc.rsplit("@", 1)[-1]
            scope = f"{url.scheme}://{authority}{url.path.rstrip('/')}"
            return parse_allocation(body.decode("utf-8"), scope=scope)
        finally:
            response.release()

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        """Return the current OpenSandbox lifecycle status."""
        get_info = getattr(handle.raw, "get_info", None)
        if get_info is None:
            return SandboxStatus.UNKNOWN
        info = await self._await_sdk_operation(
            get_info,
            operation="get_info",
            sandbox_id=handle.sandbox_id,
            timeout_s=float(self._connection.request_timeout_s)
            if self._connection.request_timeout_s is not None
            else None,
            replay_safe=True,
        )
        raw_status = getattr(info, "status", None)
        return _to_sandbox_status(getattr(raw_status, "state", None) if raw_status is not None else None)

    def _command_retry_count(self) -> int:
        return self._operations.command_retries

    @_names_command
    async def _exec(
        self,
        handle: SandboxHandle,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
        retries: int | None = None,
        on_stdout: Callable[[str], None] | None = None,
    ) -> SandboxExecResult:
        """Run shell text or an argument list in an OpenSandbox sandbox; ``on_stdout`` receives stdout lines live.

        An argument list whose program execd cannot start is a command failure with a shell's exit status: 127 when
        the program is not found, 126 when it cannot be executed.
        """
        _, _, RunCommandOpts, _, _ = _require_opensandbox_sdk()
        if not isinstance(command, str) and not _sdk_sends_argv():
            raise SandboxExecArgvUnsupportedError(
                f"OpenSandbox runs an argument list without a shell with {ARGV_SDK_REQUIREMENT}; install it, "
                "or pass shell text"
            )

        opts_kwargs: dict[str, Any] = {}
        if cwd is not None:
            opts_kwargs["working_directory"] = cwd
        if env is not None:
            opts_kwargs["envs"] = env
        if timeout_s is not None:
            opts_kwargs["timeout"] = timedelta(seconds=timeout_s)

        effective_command = command if isinstance(command, str) else list(command)
        if isinstance(user, int):
            opts_kwargs["uid"] = user
        elif user == "root":
            opts_kwargs["uid"] = 0
        elif isinstance(user, str):
            if not isinstance(command, str):
                raise SandboxExecArgvUnsupportedError(
                    "OpenSandbox switches to a user name only through su, which runs a shell; run an argument "
                    "list with a numeric uid or 'root' as its user"
                )
            effective_command = f"su -s /bin/sh -c {shlex.quote(command)} {shlex.quote(user)}"

        sdk_timeout_s = (
            float(timeout_s) + self._operations.command_timeout_headroom_s
            if timeout_s is not None
            else (
                float(self._connection.request_timeout_s) if self._connection.request_timeout_s is not None else None
            )
        )
        effective_retries = self._command_retry_count() if retries is None else retries

        # An exception from the caller's callback is the caller's, not the provider's. It ends the forwarding, and is
        # raised unchanged once the command has ended; the polled path interrupts the command first.
        callback_errors: list[Exception] = []

        def forward(text: str) -> bool:
            """Give ``text`` to the caller's callback; whether the callback still takes output."""
            if not callback_errors:
                try:
                    on_stdout(text)
                except Exception as error:
                    callback_errors.append(error)
            return not callback_errors

        async def _dispatch() -> SandboxExecResult:
            if self._operations.background_exec:
                return await self._exec_background(
                    handle,
                    effective_command,
                    opts_kwargs,
                    sdk_timeout_s=sdk_timeout_s,
                    total_timeout_s=timeout_s,
                    retries=effective_retries,
                    on_stdout=forward if on_stdout is not None else None,
                )

            run_kwargs: dict[str, Any] = {"opts": RunCommandOpts(**opts_kwargs)}
            if on_stdout is not None:
                from opensandbox.models.execd import ExecutionHandlers

                async def forward_stdout(message: Any) -> None:
                    # Newer execd keeps each line's ending in the event; older execd strips it.
                    text = message.text
                    forward(text if text.endswith(("\n", "\r")) else text + "\n")

                run_kwargs["handlers"] = ExecutionHandlers(on_stdout=forward_stdout)
            execution = await self._submit_command(
                lambda: handle.raw.commands.run(effective_command, **run_kwargs),
                operation="command run",
                sandbox_id=handle.sandbox_id,
                timeout_s=sdk_timeout_s,
                retries=effective_retries,
            )
            if refusal := _root_launch_refusal(execution, uid=opts_kwargs.get("uid")):
                return refusal
            if unstarted := _unstartable_program(effective_command, _launch_failure_message(execution)):
                return unstarted
            stdout = "\n".join(msg.text for msg in execution.logs.stdout) or None
            stderr_parts = [msg.text for msg in execution.logs.stderr]
            if execution.error is not None:
                stderr_parts.append(f"{execution.error.name}: {execution.error.value}")
            return_code, error_type, note = _execution_outcome(
                execution, operation="exec", sandbox_id=handle.sandbox_id, execution_id=getattr(execution, "id", None)
            )
            if note is not None:
                stderr_parts.append(note)
            stderr = "\n".join(stderr_parts) or None

            return SandboxExecResult(stdout=stdout, stderr=stderr, return_code=return_code, error_type=error_type)

        # Backstop for wedges the inner deadlines miss. Background exec polls, so
        # sdk_timeout_s bounds a single request rather than the command: without
        # timeout_s there is nothing to cap against.
        operation_deadline: float | None = None
        try:
            if sdk_timeout_s is None or (self._operations.background_exec and timeout_s is None):
                result = await _dispatch()
            else:
                hard_cap_s = 2.0 * float(sdk_timeout_s) + self._operations.exec_hard_cap_slack_s
                # asyncio.timeout instead of wait_for: since Python 3.11
                # asyncio.TimeoutError IS builtin TimeoutError, so a wait_for-based
                # cap would also catch timeouts raised INSIDE the dispatch (e.g. an
                # SDK request timeout) and relabel them as a hard-cap trip.
                hard_cap = asyncio.timeout(hard_cap_s)
                operation_deadline = hard_cap.when()
                try:
                    async with hard_cap:
                        result = await _dispatch()
                except TimeoutError as e:
                    if not hard_cap.expired():
                        raise
                    raise opensandbox_failure(
                        operation="exec",
                        sandbox_id=handle.sandbox_id,
                        cause=e,
                        failure_kind=PROVIDER_IO_TIMEOUT,
                        reason=f"OpenSandbox exec exceeded hard cap of {hard_cap_s:g}s; the command outcome is "
                        f"unknown (sandbox_id={handle.sandbox_id!r})",
                    ) from e
        except Exception as error:
            if isinstance(error, NgFailureEvent) and (
                error.operation == "command status"
                or error.failure_kind in (PROVIDER_OOM_KILLED, PROVIDER_STATUS_UNAVAILABLE)
            ):
                raise
            deadline = asyncio.get_running_loop().time() + self._diagnostics.timeout_s
            if operation_deadline is not None:
                deadline = min(deadline, operation_deadline)
            answers = _LifecycleAnswers()
            evidence = await self._sandbox_death_evidence(handle, deadline=deadline, answers=answers)
            if evidence is not None:
                raise opensandbox_failure(
                    facts=answers.details(now=asyncio.get_running_loop().time()),
                    operation="exec",
                    sandbox_id=handle.sandbox_id,
                    cause=error,
                    failure_kind=evidence.failure_kind,
                    reason=evidence.message,
                    provider_status_reason=evidence.provider_status_reason,
                ) from error
            if isinstance(error, NgFailureEvent):
                answers.add_to(error, now=asyncio.get_running_loop().time())
                raise
            raise opensandbox_failure(
                facts=answers.details(now=asyncio.get_running_loop().time()),
                operation="exec",
                sandbox_id=handle.sandbox_id,
                cause=error,
            ) from error
        if callback_errors:
            raise callback_errors[0]
        return result

    async def _sandbox_death_evidence(
        self,
        handle: SandboxHandle,
        *,
        deadline: float,
        poll: bool = True,
        answers: _LifecycleAnswers | None = None,
    ) -> _SandboxDeathNotice | None:
        """One evidence path for exec and PTY, bounded by the caller's existing deadline.

        Lifecycle reasons do not identify the affected container, so even OOMKilled
        establishes only unavailability. A recognized control-plane container report
        or optional inspect can confirm OOM for the current user container.
        ``answers`` receives what the lifecycle API said, also when it proves nothing.
        """
        loop = asyncio.get_running_loop()
        if answers is None:
            answers = _LifecycleAnswers()
        terminal_notice = None
        inspected = False
        while (remaining := deadline - loop.time()) > 0:
            get_info = getattr(handle.raw, "get_info", None)
            if get_info is not None:
                try:
                    async with asyncio.timeout(min(self._diagnostics.request_timeout_s, remaining)):
                        info = await get_info()
                    status = getattr(info, "status", None)
                    answers.answered(status, now=loop.time())
                    if evidence := _lifecycle_oom_evidence(info, sandbox_id=handle.sandbox_id):
                        return evidence
                    state, reason = getattr(status, "state", None), getattr(status, "reason", None)
                    if _to_sandbox_status(state) in {SandboxStatus.ERROR, SandboxStatus.STOPPED}:
                        # The lifecycle API exposes a workload reason without a container identity.
                        # Keep OOMKilled as evidence, but do not attribute a possible sidecar OOM.
                        # Keep the control plane's own report as bounded evidence: it is what tells a reader
                        # whether the workload hit its limit or was evicted. It never changes the failure kind.
                        report = getattr(status, "message", None)
                        detail = f", message={report[:256]!r}" if isinstance(report, str) and report else ""
                        terminal_notice = _SandboxDeathNotice(
                            f"Sandbox is unavailable; lifecycle status: state={state!r}, "
                            f"reason={str(reason)[:256]!r}{detail}",
                            failure_kind=PROVIDER_UNAVAILABLE,
                            provider_status_reason=reason if isinstance(reason, str) else None,
                        )
                except Exception as error:
                    # Optional diagnosis must not replace the original failure.
                    answers.failed(error)
            # An early inspect can precede termination. Recheck once when lifecycle
            # first becomes terminal, using only the original deadline's remainder.
            if (
                self._diagnostics.inspect_oom
                and (not inspected or terminal_notice is not None)
                and deadline > loop.time()
            ):
                inspected = True
                try:
                    evidence = await self._control_plane_inspect_oom_evidence(handle, deadline=deadline)
                except Exception:
                    evidence = None
                if evidence is not None:
                    if exited := re.search(r"\bexit=(\d{1,3})\b", evidence):
                        answers.container_exit_code = int(exited[1])
                    return _SandboxDeathNotice(
                        f"Sandbox was OOM-killed: inspect confirms {evidence}",
                        failure_kind=PROVIDER_OOM_KILLED,
                        provider_status_reason=terminal_notice.provider_status_reason if terminal_notice else None,
                    )
            if terminal_notice is not None or get_info is None or not poll:
                return terminal_notice
            await asyncio.sleep(min(self._diagnostics.poll_interval_s, max(0, deadline - loop.time())))
        return terminal_notice

    async def _control_plane_inspect_oom_evidence(self, handle: SandboxHandle, *, deadline: float) -> str | None:
        """Opt-in OpenSandbox 1.1.0 text fallback; no supported structured equivalent is assumed."""
        import aiohttp

        from nemo_gym.client import http_client

        remaining = min(self._diagnostics.request_timeout_s, deadline - asyncio.get_running_loop().time())
        if remaining <= 0:
            return None
        config = self._connection_config(request_timeout_s=remaining)
        url = f"{config.get_base_url().rstrip('/')}/sandboxes/{quote(handle.sandbox_id, safe='')}/diagnostics/inspect"
        api_key = config.get_api_key()
        headers = {"OPEN-SANDBOX-API-KEY": api_key} if api_key else {}
        try:
            async with asyncio.timeout(remaining):
                response = await http_client.request(
                    "GET",
                    url,
                    _control=True,
                    _max_num_tries=1,
                    _server_name="opensandbox_control_plane",
                    headers=headers,
                    ssl=self._tls,
                    timeout=aiohttp.ClientTimeout(total=remaining),
                )
                async with response:
                    if response.status != 200:
                        return None
                    body = await response.content.read(65537)
        except (aiohttp.ClientError, TimeoutError):
            return None
        if len(body) > 65536:
            return None
        return _inspect_oom_evidence(body.decode("utf-8", errors="replace"))

    async def _pty_failure(self, handle: SandboxHandle, cause: BaseException) -> NgFailureEvent:
        deadline = asyncio.get_running_loop().time() + self._diagnostics.timeout_s
        answers = _LifecycleAnswers()
        evidence = await self._sandbox_death_evidence(handle, deadline=deadline, answers=answers)
        return opensandbox_failure(
            facts=answers.details(now=asyncio.get_running_loop().time()),
            operation="pty",
            sandbox_id=handle.sandbox_id,
            cause=cause,
            failure_kind=evidence.failure_kind if evidence is not None else PROVIDER_COMMAND_OUTCOME_UNKNOWN,
            reason=evidence.message if evidence is not None else "PTY connection lost; command outcome is unknown",
            provider_status_reason=evidence.provider_status_reason if evidence is not None else None,
        )

    async def _exec_background(
        self,
        handle: SandboxHandle,
        command: str | list[str],
        opts_kwargs: dict[str, Any],
        *,
        sdk_timeout_s: float | None,
        total_timeout_s: int | float | None,
        retries: int,
        on_stdout: Callable[[str], bool] | None = None,
    ) -> SandboxExecResult:
        """Register this command's poll for checkpoint polling scopes, and release it on every exit."""
        poll = _BackgroundCommandPoll(parked=handle.sandbox_id in self._parked_poll_scopes)
        self._command_polls.setdefault(handle.sandbox_id, set()).add(poll)
        try:
            return await self._exec_background_polled(
                handle,
                command,
                opts_kwargs,
                sdk_timeout_s=sdk_timeout_s,
                total_timeout_s=total_timeout_s,
                retries=retries,
                poll=poll,
                on_stdout=on_stdout,
            )
        finally:
            polls = self._command_polls[handle.sandbox_id]
            polls.discard(poll)
            if not polls:
                del self._command_polls[handle.sandbox_id]

    async def _exec_background_polled(
        self,
        handle: SandboxHandle,
        command: str | list[str],
        opts_kwargs: dict[str, Any],
        *,
        sdk_timeout_s: float | None,
        total_timeout_s: int | float | None,
        retries: int,
        poll: _BackgroundCommandPoll,
        on_stdout: Callable[[str], bool] | None = None,
    ) -> SandboxExecResult:
        """Run a command as a background execution polled via short requests.

        The logs endpoint returns one combined stream, so unlike the foreground
        path ``stdout`` carries both streams and ``stderr`` is set only when the
        sandbox itself reports an error. ``on_stdout`` receives that combined
        output as each poll finds more of it, and returns whether it takes more:
        once it does not, the command is interrupted.

        Gym enforces ``total_timeout_s`` itself: once its own deadline passes
        while the command is still running, it interrupts the command and
        returns the timeout result, as the session path does. execd reports its
        own timeout kill only as a signal death, so its timer is moved past
        Gym's deadline and serves as a backstop.
        """
        _, _, RunCommandOpts, _, _ = _require_opensandbox_sdk()
        background_opts = dict(opts_kwargs)
        background_opts["background"] = True
        command_timeout_s = float(total_timeout_s) if total_timeout_s else None
        if command_timeout_s is not None:
            background_opts["timeout"] = timedelta(
                seconds=command_timeout_s + self._operations.command_timeout_headroom_s / 2
            )

        loop = asyncio.get_running_loop()

        def run_command() -> Awaitable[Any]:
            return handle.raw.commands.run(command, opts=RunCommandOpts(**background_opts))

        execution = await self._submit_command(
            run_command,
            operation="command run (background submit)",
            sandbox_id=handle.sandbox_id,
            timeout_s=sdk_timeout_s,
            retries=retries,
        )
        if refusal := _root_launch_refusal(execution, uid=opts_kwargs.get("uid")):
            return refusal
        if unstarted := _unstartable_program(command, _launch_failure_message(execution)):
            return unstarted
        execution_id = getattr(execution, "id", None)
        if not execution_id:
            raise opensandbox_failure(
                operation="exec",
                sandbox_id=handle.sandbox_id,
                failure_kind=PROVIDER_COMMAND_OUTCOME_UNKNOWN,
                reason="OpenSandbox background command did not return an execution id",
            )
        command_deadline = loop.time() + command_timeout_s if command_timeout_s is not None else None
        timed_out = False

        # The server enforces the command timeout; leave the client headroom.
        deadline = (
            loop.time() + float(total_timeout_s) + self._operations.command_timeout_headroom_s
            if total_timeout_s is not None
            else None
        )
        poll_timeout_s = (
            float(self._connection.request_timeout_s) if self._connection.request_timeout_s is not None else 60.0
        )
        # Status polls are sub-second GETs; against an unreachable sandbox each
        # one would otherwise hang for the shared budget above (tuned for long
        # submits) per retry before the typed failure fires.
        status_timeout_s = self._operations.status_poll_timeout_s
        if status_timeout_s is None:
            status_timeout_s = poll_timeout_s

        status_failure_deadline: float | None = None
        diagnostic_remaining_s = 0.0
        status_failure_error: NgFailureEvent | None = None
        lifecycle_answers = _LifecycleAnswers()
        seen_running = False
        # Where the next read of the command's output for `on_stdout` starts (execd's byte cursor).
        log_cursor = 0
        interrupted = False

        async def forward_output(*, timeout_s: float, retries: int) -> bool:
            """Give `on_stdout` the output after `log_cursor`; whether there was any."""
            nonlocal log_cursor, interrupted
            new = await self._await_sdk_operation(
                lambda: handle.raw.commands.get_background_command_logs(execution_id, log_cursor),
                operation="command logs",
                sandbox_id=handle.sandbox_id,
                timeout_s=timeout_s,
                retries=retries,
                is_retryable=lambda error: not _is_deleted_output_error(error),
                replay_safe=True,
            )
            # execd's cursor is the byte offset after what it returned; text decoded from output that is not
            # UTF-8 has a different length, so the bytes are counted only when it sends none.
            cursor = getattr(new, "cursor", None)
            next_cursor = cursor if cursor is not None else log_cursor + len((new.content or "").encode())
            if not new.content or next_cursor <= log_cursor:
                return False
            log_cursor = next_cursor
            if not on_stdout(new.content) and not interrupted:
                # Nothing takes the command's output any more, so it is not left to run to its timeout.
                interrupted = True
                with suppress(Exception):
                    await self._await_sdk_call(
                        handle.raw.commands.interrupt(execution_id),
                        operation="command interrupt",
                        sandbox_id=handle.sandbox_id,
                        timeout_s=timeout_s,
                    )
            return True

        poll_interval = min(self._operations.background_poll_initial_s, self._operations.background_poll_interval_s)
        while True:
            # A parked sandbox is being snapshotted and may not answer: ask once the park ends,
            # with a fresh status-recovery window, since the park, not the sandbox, kept the status unanswered.
            # A park that outlasts the client wait ends it below like any other wait: the park is not exempt.
            if handle.sandbox_id in self._parked_poll_scopes or poll.parked:
                await self._wait_while_parked(handle.sandbox_id, poll, deadline=deadline)
                status_failure_deadline = None
                status_failure_error = None
            poll.parked = False
            limits = [value for value in (deadline, status_failure_deadline) if value is not None]
            remaining = min(limits) - loop.time() if limits else None
            if remaining is not None and remaining <= 0:
                # Answers belong to the current run of failed status reads; a status that was read ends it.
                state_details = {}
                if status_failure_deadline is not None:
                    state_details = lifecycle_answers.details(now=loop.time())
                if status_failure_deadline is not None and (deadline is None or status_failure_deadline < deadline):
                    failure_kind = PROVIDER_STATUS_UNAVAILABLE
                    reason = (
                        "OpenSandbox command status unavailable beyond recovery deadline; command outcome is unknown"
                    )
                else:
                    failure_kind = PROVIDER_COMMAND_OUTCOME_UNKNOWN
                    reason = "OpenSandbox client wait expired; command completion is unknown"
                    if seen_running:
                        reason += "; last observed running=True"
                raise opensandbox_failure(
                    operation="command status",
                    sandbox_id=handle.sandbox_id,
                    execution_id=execution_id,
                    failure_kind=failure_kind,
                    cause=status_failure_error,
                    reason=reason,
                    facts=state_details,
                ) from status_failure_error
            try:
                status = await self._await_sdk_call(
                    handle.raw.commands.get_command_status(execution_id),
                    operation="command status",
                    sandbox_id=handle.sandbox_id,
                    timeout_s=min(status_timeout_s, remaining) if remaining is not None else status_timeout_s,
                )
            except Exception as error:
                if poll.parked:
                    # A park began while this request was in flight, so the sandbox may have been unresponsive for
                    # the checkpoint rather than lost: ask again once the park ends.
                    LOGGER.warning(
                        "Forgave a failed OpenSandbox command status during a checkpoint park; "
                        "sandbox_id=%r, execution_id=%r: %s",
                        handle.sandbox_id,
                        execution_id,
                        error,
                    )
                    continue
                failure = (
                    error
                    if isinstance(error, NgFailureEvent)
                    else opensandbox_failure(
                        operation="command status",
                        sandbox_id=handle.sandbox_id,
                        execution_id=execution_id,
                        cause=error,
                    )
                )
                observe_failure(failure)
                if status_failure_deadline is None:
                    lifecycle_answers = _LifecycleAnswers()
                    status_failure_deadline = loop.time() + self._operations.status_recovery_timeout_s
                    if deadline is not None:
                        status_failure_deadline = min(status_failure_deadline, deadline)
                    diagnostic_remaining_s = self._diagnostics.timeout_s
                status_failure_error = failure
                # Keep the unused diagnostic budget for later status failures:
                # lifecycle/inspect evidence may arrive after the first lookup.
                diagnostic_started = loop.time()
                diagnostic_deadline = min(status_failure_deadline, diagnostic_started + diagnostic_remaining_s)
                action = failure_outcome_policy(
                    failure,
                    config=self._operations.outcome_policy,
                    classification=self._operations.outcome_policy.classification,
                )
                # A final 410 has no later status retry to discover a delayed lifecycle
                # update. Spend only the remaining diagnostic budget awaiting that report.
                evidence = await self._sandbox_death_evidence(
                    handle,
                    deadline=diagnostic_deadline,
                    poll=failure.http_status == 410 and action != OutcomeAction.RETRY,
                    answers=lifecycle_answers,
                )
                diagnostic_remaining_s = max(0.0, diagnostic_remaining_s - (loop.time() - diagnostic_started))
                if evidence is not None:
                    raise opensandbox_failure(
                        operation="command status",
                        sandbox_id=handle.sandbox_id,
                        execution_id=execution_id,
                        failure_kind=evidence.failure_kind,
                        cause=failure,
                        reason=evidence.message,
                        provider_status_reason=evidence.provider_status_reason,
                        facts=lifecycle_answers.details(now=loop.time()),
                    ) from failure
                if action != OutcomeAction.RETRY:
                    lifecycle_answers.add_to(failure, now=loop.time())
                    if failure is error:
                        raise
                    raise failure from error
            else:
                status_failure_deadline = None
                status_failure_error = None
                if (
                    not all(hasattr(status, name) for name in ("running", "exit_code"))
                    or type(status.running) is not bool
                ):
                    raise opensandbox_failure(
                        operation="command status",
                        sandbox_id=handle.sandbox_id,
                        execution_id=execution_id,
                        failure_kind=PROVIDER_COMMAND_OUTCOME_UNKNOWN,
                        reason="OpenSandbox command status has missing or invalid running/exit_code fields",
                    )
                if status.running is False:
                    break
                seen_running = True
                if on_stdout is not None:
                    try:
                        await forward_output(timeout_s=status_timeout_s, retries=0)
                    except Exception as error:
                        # Not the command's failure: a later poll, or the reads at its end, forward what this missed.
                        LOGGER.debug("OpenSandbox command output not read while it runs: %r", error)
                if command_deadline is not None and not timed_out and loop.time() >= command_deadline:
                    timed_out = await self._interrupt_at_deadline(
                        handle, execution_id, timeout_s=command_timeout_s, request_timeout_s=status_timeout_s
                    )
                    # One attempt: if the interrupt fails, execd's backstop timer still stops the command.
                    command_deadline = None
            limits = [value for value in (deadline, status_failure_deadline) if value is not None]
            # Wake at Gym's command deadline, but once it has passed (e.g. while status reads fail) it must not
            # zero the polling and backoff delay.
            if command_deadline is not None and command_deadline > loop.time():
                limits.append(command_deadline)
            # Retry caps must not shorten the configured polling cadence, even when the cap is zero.
            delay = max(
                poll_interval,
                _retry_delay(
                    status_failure_error, fallback=poll_interval, max_delay_s=self._operations.retry_max_delay_s
                ),
            )
            if handle.sandbox_id in self._checkpoint_poll_scopes:
                delay = min(delay, self._operations.checkpoint_background_poll_interval_s)
            if limits:
                delay = min(delay, max(0, min(limits) - loop.time()))
            # A park or a checkpoint polling scope that starts meanwhile wakes the wait.
            await self._wait_command_poll(poll, interval_s=delay)
            poll_interval = min(poll_interval * 1.5, self._operations.background_poll_interval_s)

        # A background launch refusal may be available only in command status.
        # execd sets 255 and its fork/exec error before a child exists; a child
        # exiting 255 instead has status.error="exit status 255".
        if (
            opts_kwargs.get("uid") == 0
            and status.exit_code == 255
            and isinstance(message := getattr(status, "error", None), str)
            and _ROOT_LAUNCH_REFUSAL.fullmatch(message)
        ):
            return SandboxExecResult(None, message, 125, error_type="user_switch_unavailable")
        if status.exit_code == 255 and (unstarted := _unstartable_program(command, getattr(status, "error", None))):
            return unstarted

        # The execution has finished, so one call returns its whole buffer; the
        # cursor this endpoint reports back is the end offset rather than a
        # more-data flag, so there is no tail to follow.
        output_deleted = False
        # A parked sandbox is being snapshotted and may not answer: read the logs once the park ends, or once the
        # client wait has run out, when the read is tried anyway and fails the command if it gets no answer.
        await self._wait_while_parked(handle.sandbox_id, poll, deadline=deadline)
        try:
            logs = await self._await_sdk_operation(
                lambda: handle.raw.commands.get_background_command_logs(execution_id),
                operation="command logs",
                sandbox_id=handle.sandbox_id,
                timeout_s=poll_timeout_s,
                retries=self._operations.retries,
                is_retryable=lambda error: not _is_deleted_output_error(error),
                replay_safe=True,
            )
        except TimeoutError as error:
            raise opensandbox_failure(operation="provider I/O", sandbox_id=handle.sandbox_id, cause=error) from error
        except Exception as error:
            # A command that cleaned the temporary directory (e.g. a verifier resetting its
            # scratch roots), or another one in the same sandbox, deleted execd's output file.
            # The status read above holds the authoritative exit code; without one there is no
            # evidence of how the command ended, so that case still raises, as does any other
            # error, including a reworded execd message.
            if not _is_deleted_output_error(error) or status.exit_code is None:
                raise
            LOGGER.warning(
                "OpenSandbox command output file was deleted; keeping the command's exit status %r. "
                "sandbox_id=%r execution_id=%r",
                status.exit_code,
                handle.sandbox_id,
                execution_id,
            )
            logs = None
            output_deleted = True
        stdout = getattr(logs, "content", None) or None
        if on_stdout is not None and not output_deleted:
            # execd returns a bounded amount of output per read, so the rest is read on from the cursor until a
            # read brings nothing: output past that bound reaches `on_stdout` too. Where a read ended inside a
            # multi-byte character, the streamed text shows a replacement character on each side of the cut.
            try:
                while await forward_output(timeout_s=poll_timeout_s, retries=self._operations.retries):
                    pass
            except Exception as error:
                if not _is_deleted_output_error(error):
                    raise
        status_error = getattr(status, "error", None)
        stderr = status_error or None
        if output_deleted:
            stderr = f"{stderr}\n{DELETED_OUTPUT_NOTE}" if stderr else DELETED_OUTPUT_NOTE
        if timed_out:
            note = f"Command timed out after {command_timeout_s:g}s; Gym interrupted it"
            return SandboxExecResult(stdout, f"{stderr}\n{note}" if stderr else note, 124, error_type="timeout")
        error_type = None
        if status.exit_code is not None:
            if status.exit_code == 0 and status_error is not None:
                raise opensandbox_failure(
                    operation="exec",
                    sandbox_id=handle.sandbox_id,
                    execution_id=execution_id,
                    failure_kind=PROVIDER_COMMAND_OUTCOME_UNKNOWN,
                    reason="OpenSandbox background command reported both exit code 0 and an error",
                )
            return_code = status.exit_code
        else:
            raise opensandbox_failure(
                operation="exec",
                sandbox_id=handle.sandbox_id,
                execution_id=execution_id,
                failure_kind=PROVIDER_COMMAND_OUTCOME_UNKNOWN,
                reason="OpenSandbox background command finished without an exit code",
            )

        return SandboxExecResult(stdout=stdout, stderr=stderr, return_code=return_code, error_type=error_type)

    async def _interrupt_at_deadline(
        self, handle: SandboxHandle, execution_id: str, *, timeout_s: float, request_timeout_s: float
    ) -> bool:
        """Interrupt a background command still running at Gym's deadline; whether the interrupt was accepted."""
        observe_failure(
            opensandbox_failure(
                operation="command status",
                sandbox_id=handle.sandbox_id,
                execution_id=execution_id,
                failure_kind=PROVIDER_COMMAND_TIMEOUT,
                reason=f"Gym command deadline expired after {timeout_s:g}s",
            )
        )
        try:
            await self._await_sdk_call(
                handle.raw.commands.interrupt(execution_id),
                operation="command interrupt",
                sandbox_id=handle.sandbox_id,
                timeout_s=request_timeout_s,
            )
        except Exception as error:
            # The command may have finished on its own just before the interrupt; its status says how it ended.
            observe_failure(
                error
                if isinstance(error, NgFailureEvent)
                else opensandbox_failure(
                    operation="command interrupt", sandbox_id=handle.sandbox_id, execution_id=execution_id, cause=error
                )
            )
            return False
        return True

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
        """Run shell text, or an argument list without a shell (``exec_takes_argv``), inside an OpenSandbox sandbox."""
        return await self._exec(
            handle,
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            user=user,
            retries=self._command_retry_count(),
        )

    @_names_command
    async def exec_with_background_services(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        """Preserve background services that redirect their stdout and stderr."""
        if timeout_s is not None and timeout_s < 0:
            raise ValueError("timeout_s must be nonnegative")
        # Native bash sessions expose only a working directory. Apply overrides
        # inside the session, with env after su so account defaults cannot replace
        # task-provided values. Quote argv rather than interpolating shell assignments.
        if env:
            command = shlex.join(
                ["env", "--", *(f"{key}={value}" for key, value in env.items()), "bash", "-c", command]
            )
        if user is not None:
            # su requires an account name; resolve numeric UIDs inside the sandbox.
            account = f'"$(id -nu -- {user})"' if isinstance(user, int) else shlex.quote(user)
            command = f"su -s /bin/sh -c {shlex.quote(command)} -- {account}"
        commands = handle.raw.commands
        try:
            session_id = await self._await_sdk_call(
                commands.create_session(working_directory=cwd),
                operation="create bash session",
                sandbox_id=handle.sandbox_id,
                timeout_s=self._connection.request_timeout_s,
            )
        except Exception as error:
            raise opensandbox_failure(
                operation="create bash session", sandbox_id=handle.sandbox_id, cause=error
            ) from error

        # A nested shell keeps exit/exec in the command from replacing the SDK's
        # session wrapper. The client owns the deadline: the SDK's own timeout can
        # kill only the shell and then hang waiting for a child's output pipe.
        async def run_in_session() -> Any:
            try:
                return await commands.run_in_session(
                    session_id, f"bash -c {shlex.quote(command)}", timeout=timedelta(0)
                )
            except TimeoutError as error:
                raise opensandbox_failure(
                    operation="run_in_session", sandbox_id=handle.sandbox_id, cause=error
                ) from error

        task = asyncio.create_task(run_in_session())

        async def release_session() -> None:
            try:
                # Delete while the request is still active: execd then knows the
                # process group to kill. After normal completion it only drops
                # session state; background services live until sandbox teardown.
                try:
                    await self._await_sdk_call(
                        commands.delete_session(session_id),
                        operation="delete bash session",
                        sandbox_id=handle.sandbox_id,
                        timeout_s=10,
                    )
                except Exception as error:
                    raise opensandbox_failure(
                        operation="delete bash session", sandbox_id=handle.sandbox_id, cause=error
                    ) from error
                if not task.done():
                    await asyncio.wait({task}, timeout=10)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        primary_error: BaseException | None = None
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout_s)
            timed_out = not done
            if done and not task.cancelled():
                primary_error = task.exception()
            if timed_out:
                observe_failure(
                    opensandbox_failure(
                        operation="command session",
                        sandbox_id=handle.sandbox_id,
                        execution_id=session_id,
                        failure_kind=PROVIDER_COMMAND_TIMEOUT,
                        reason=f"Gym command session deadline expired after {timeout_s:g}s",
                    )
                )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            cleanup = asyncio.create_task(release_session())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                try:
                    await cleanup
                except Exception as error:
                    observe_failure(error)
                raise
            except Exception as error:
                if primary_error is None:
                    raise
                # Cleanup is a separate failed operation, not the cause of the command failure.
                observe_failure(error)

        if task.done() and not task.cancelled():
            task_error = task.exception()
            if isinstance(task_error, NgFailureEvent):
                raise task_error
        if timed_out and (task.cancelled() or task.exception() is not None):
            return SandboxExecResult(
                None,
                f"Command timed out after {timeout_s:g}s; OpenSandbox command session was deleted",
                124,
                error_type="timeout",
            )
        try:
            execution = task.result()
        except Exception as error:
            raise opensandbox_failure(operation="run_in_session", sandbox_id=handle.sandbox_id, cause=error) from error
        stdout = "\n".join(msg.text for msg in execution.logs.stdout) or None
        stderr_parts = [msg.text for msg in execution.logs.stderr]
        if timed_out:
            stderr_parts.append(f"Command timed out after {timeout_s:g}s; OpenSandbox command session was deleted")
            return SandboxExecResult(stdout, "\n".join(stderr_parts), 124, error_type="timeout")
        if execution.error is not None:
            stderr_parts.append(f"{execution.error.name}: {execution.error.value}")
        return_code, error_type, note = _execution_outcome(
            execution,
            operation="run_in_session",
            sandbox_id=handle.sandbox_id,
            execution_id=getattr(execution, "id", None),
        )
        if note is not None:
            stderr_parts.append(note)
        return SandboxExecResult(stdout, "\n".join(stderr_parts) or None, return_code, error_type)

    def _pty_http_client(self) -> Any:
        """Return the aiohttp client for one PTY session (same ``tls_verify`` as the SDK transport)."""
        import aiohttp

        if self._tls is not True:
            return aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=self._tls))
        return aiohttp.ClientSession()

    async def _pty_session_missing(
        self, base_url: str, headers: dict[str, str], session_id: str, request_timeout_s: float | None
    ) -> bool:
        """True only when execd itself reports the PTY session does not exist.

        A proxy 404 (route not registered yet) lacks execd's error code, and a
        failed check is treated as unknown so the attach proceeds as before.
        """
        import aiohttp

        try:
            async with self._pty_http_client() as client:
                async with client.get(
                    f"{base_url}/pty/{session_id}",
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=request_timeout_s),
                ) as response:
                    return response.status == 404 and "CONTEXT_NOT_FOUND" in await response.text()
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False  # unknown: keep the takeover retries

    async def _pty_target(self, handle: SandboxHandle) -> tuple[str, dict[str, str], float | None]:
        """Resolve the sandbox's execd base URL, headers and request timeout."""
        from opensandbox.constants import DEFAULT_EXECD_PORT

        # A None connection timeout would also disable aiohttp's own 300s
        # default, leaving create/attach unbounded against a stalled proxy.
        request_timeout_s = (
            float(self._connection.request_timeout_s) if self._connection.request_timeout_s is not None else 300.0
        )
        endpoint = await self._await_sdk_operation(
            lambda: handle.raw.get_endpoint(DEFAULT_EXECD_PORT),
            operation="get_pty_endpoint",
            replay_safe=True,
            sandbox_id=handle.sandbox_id,
            timeout_s=request_timeout_s,
        )
        headers = dict(endpoint.headers)
        if self._connection.api_key:
            headers["OPEN-SANDBOX-API-KEY"] = self._connection.api_key
        return f"{self._connection.protocol}://{endpoint.endpoint}", headers, request_timeout_s

    async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> SandboxPtySession:
        """Open an interactive execd PTY session inside a sandbox."""
        from nemo_gym.sandbox.providers.opensandbox.pty import open_pty_session

        base_url, headers, request_timeout_s = await self._pty_target(handle)
        session = await open_pty_session(
            client=self._pty_http_client(),
            base_url=base_url,
            headers=headers,
            spec=spec,
            request_timeout_s=request_timeout_s,
            sandbox_id=handle.sandbox_id,
            diagnose=lambda cause: self._pty_failure(handle, cause),
        )
        session._sandbox_id = handle.sandbox_id
        await self._retire_closed_pty_sessions()
        self._pty_sessions.add(session)
        return session

    async def attach_pty(
        self,
        handle: SandboxHandle,
        session_id: str,
        *,
        takeover: bool = True,
        since: int | None = None,
    ) -> SandboxPtySession:
        """Re-attach to an existing execd PTY session by id."""
        from nemo_gym.sandbox.providers.opensandbox.pty import _PTY_TAKEOVER_RETRY_DELAYS, attach_pty_session

        base_url, headers, request_timeout_s = await self._pty_target(handle)
        # execd refuses a missing session with the same close as a held one (for
        # example after a pause replaced the runtime), which the takeover retries
        # below would ride out for tens of seconds. Ask first.
        if await self._pty_session_missing(base_url, headers, session_id, request_timeout_s):
            raise opensandbox_failure(
                operation="attach_pty",
                sandbox_id=handle.sandbox_id,
                failure_kind=PROVIDER_PTY_UNAVAILABLE,
                reason=f"PTY session {session_id} not found",
            )
        if takeover:
            # Release our own live attachment first, so the takeover below has
            # nothing to evict and cannot be refused as "already attached".
            for stale in [s for s in self._pty_sessions if s.session_id == session_id and not s.closed]:
                try:
                    await stale.detach()
                except NgFailureEvent:
                    pass  # already dead; the retry loop below rides out eviction
        # A takeover evicts the attached client, and execd waits for that
        # client to acknowledge. A half-open peer (silently dropped along the
        # proxy path) cannot answer, so execd's eviction times out and the
        # attach comes back as a policy-violation close — reported as "already
        # has an attached client" — while the stale client is torn down in the
        # background. A fresh attempt then lands, so retry exactly that case.
        for delay in (*_PTY_TAKEOVER_RETRY_DELAYS, None):
            try:
                session = await attach_pty_session(
                    client=self._pty_http_client(),
                    base_url=base_url,
                    headers=headers,
                    session_id=session_id,
                    takeover=takeover,
                    since=since,
                    request_timeout_s=request_timeout_s,
                    sandbox_id=handle.sandbox_id,
                    diagnose=lambda cause: self._pty_failure(handle, cause),
                )
                break
            except NgFailureEvent as e:
                if not takeover or e.failure_kind != PROVIDER_PTY_BUSY:
                    raise
                if delay is None:
                    # The eviction never completed across every retry. When the
                    # sandbox itself is gone (node loss, OOM kill) the stale
                    # attachment can never acknowledge its eviction, so the
                    # takeover is refused forever — report the sandbox's death
                    # instead of the refusal. Keep bounded polling because the
                    # terminal lifecycle status can lag the final refusal.
                    deadline = asyncio.get_running_loop().time() + self._diagnostics.timeout_s
                    answers = _LifecycleAnswers()
                    evidence = await self._sandbox_death_evidence(handle, deadline=deadline, answers=answers)
                    if evidence is None:
                        answers.add_to(e, now=asyncio.get_running_loop().time())
                        raise
                    raise opensandbox_failure(
                        facts=answers.details(now=asyncio.get_running_loop().time()),
                        operation="pty",
                        sandbox_id=handle.sandbox_id,
                        cause=e,
                        failure_kind=evidence.failure_kind,
                        reason=evidence.message,
                        provider_status_reason=evidence.provider_status_reason,
                    ) from e
            await asyncio.sleep(delay)
        session._sandbox_id = handle.sandbox_id
        await self._retire_closed_pty_sessions()
        self._pty_sessions.add(session)
        return session

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        """Upload one local file into an OpenSandbox sandbox, streamed from disk."""
        # Opened outside the SDK wrapper, so a missing or unreadable local file is not a sandbox failure.
        with source_path.open("rb") as stream:

            async def write() -> None:
                stream.seek(0)
                await handle.raw.files.write_file(target_path, stream)

            try:
                await self._await_sdk_operation(
                    write,
                    operation="write_file",
                    sandbox_id=handle.sandbox_id,
                    timeout_s=float(self._connection.request_timeout_s)
                    if self._connection.request_timeout_s is not None
                    else None,
                )
            except TimeoutError as error:
                raise opensandbox_failure(
                    operation="provider I/O", sandbox_id=handle.sandbox_id, cause=error
                ) from error

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        """Download one file from an OpenSandbox sandbox, streamed to disk in chunks."""
        target_path.parent.mkdir(parents=True, exist_ok=True)

        async def stream() -> None:
            # A retry starts the file again, so every attempt truncates it. The writes run in a thread so a
            # large file does not block the event loop.
            with target_path.open("wb") as out:
                async for chunk in await handle.raw.files.read_bytes_stream(source_path):
                    await asyncio.to_thread(out.write, chunk)

        try:
            await self._await_sdk_operation(
                stream,
                operation="download_file",
                sandbox_id=handle.sandbox_id,
                replay_safe=True,
                # No overall deadline: the transfer time grows with the file, and the SDK client's request timeout
                # still applies to every read, so a stalled stream fails.
                timeout_s=None,
            )
        except TimeoutError as error:
            raise opensandbox_failure(operation="provider I/O", sandbox_id=handle.sandbox_id, cause=error) from error

    async def sidecar_exec(
        self,
        handle: SandboxHandle,
        sidecar: str,
        argv: list[str],
        *,
        timeout_s: int | float,
        on_stdout: Callable[[str], None] | None = None,
    ) -> SandboxExecResult:
        """Run ``argv`` in the sidecar's sandbox as execd's argv, without a shell, so the image can be distroless.

        Needs ``ARGV_SDK_REQUIREMENT``; with an older SDK it raises ``SandboxExecArgvUnsupportedError`` before
        anything runs.
        """
        return await self._exec(
            self._sidecar_handle(handle, sidecar), list(argv), timeout_s=timeout_s, on_stdout=on_stdout
        )

    async def download_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: str, target_path: Path
    ) -> None:
        """Download one file from the sidecar's sandbox."""
        await self.download_file(self._sidecar_handle(handle, sidecar), source_path, target_path)

    async def upload_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: Path, target_path: str
    ) -> None:
        """Upload one local file into the sidecar's sandbox."""
        await self.upload_file(self._sidecar_handle(handle, sidecar), source_path, target_path)

    def sidecar_host(self, handle: SandboxHandle, sidecar: str) -> str:
        """The sidecar's name, which the sandbox resolves through the hosts entry its create wrote."""
        self._sidecar_handle(handle, sidecar)  # Raises for a sidecar that is gone.
        return sidecar

    def _sidecar_handle(self, handle: SandboxHandle, sidecar: str) -> SandboxHandle:
        """The handle of a sidecar this provider created, or connected from a descriptor with its id."""
        try:
            return self._sidecars[handle.sandbox_id][sidecar]
        except KeyError:
            if sidecar in self._gone_sidecars.get(handle.sandbox_id, ()):
                raise opensandbox_failure(
                    operation="sidecar",
                    sandbox_id=handle.sandbox_id,
                    failure_kind=PROVIDER_REQUEST_FAILED,
                    reason=f"Sidecar {sidecar!r} of sandbox {handle.sandbox_id!r} no longer exists",
                ) from None
            raise RuntimeError(
                f"OpenSandbox holds no sidecar {sidecar!r} of sandbox {handle.sandbox_id!r}: it was stopped, or the "
                "sandbox was connected from a descriptor without its sidecar_ids"
            ) from None

    async def _kill_with_retry(self, kill: Callable[[], Awaitable[None]], *, sandbox_id: str) -> None:
        """Apply the same idempotent deletion and permission guards to handles and orphan cleanup."""

        async def kill_ignore_missing() -> None:
            # Terminate is idempotent: not-found means the sandbox is already
            # gone (double-termination race, or a previous run's leftover).
            # Swallow it before the retry wrapper so the 404 is never retried.
            try:
                await kill()
            except Exception as e:
                if _is_terminal_delete_error(e) or not _is_missing_sandbox_delete_error(e):
                    raise
                LOGGER.debug("OpenSandbox sandbox %r already gone; treating terminate as success", sandbox_id)

        def retry_delete(error: BaseException) -> bool:
            # This predicate is a safety constraint; the shared outcome policy
            # still selects whether the observed failure should be retried.
            return not _is_terminal_delete_error(error)

        await self._await_sdk_operation(
            kill_ignore_missing,
            operation="kill",
            sandbox_id=sandbox_id,
            timeout_s=self._operations.close_timeout_s,
            is_retryable=retry_delete,
            replay_safe=True,
        )

    async def close(self, handle: SandboxHandle) -> None:
        """Terminate the sandbox and its sidecars, and close local SDK resources."""
        sandbox_id = handle.sandbox_id
        sidecars = self._sidecars.get(sandbox_id)
        if not sidecars:
            self._sidecars.pop(sandbox_id, None)
            self._connected_sidecars.pop(sandbox_id, None)
            self._gone_sidecars.pop(sandbox_id, None)
            return await self._close_one(handle)
        # Each is deleted whatever happens to the others. One that cannot be deleted is retried by a repeated close,
        # which leaves alone a main sandbox it has deleted: that one's SDK handle is closed.
        members = [*sidecars.items(), *([] if sandbox_id in self._deleted_with_sidecars_left else [(None, handle)])]
        results = await asyncio.gather(*(self._close_one(member) for _, member in members), return_exceptions=True)
        for (name, _), result in zip(members, results):
            if isinstance(result, BaseException):
                continue
            if name is None:
                self._deleted_with_sidecars_left.add(sandbox_id)
            else:
                del sidecars[name]
        if not sidecars:
            del self._sidecars[sandbox_id]
            self._connected_sidecars.pop(sandbox_id, None)
            self._gone_sidecars.pop(sandbox_id, None)
            self._deleted_with_sidecars_left.discard(sandbox_id)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _close_one(self, handle: SandboxHandle) -> None:
        """Terminate one sandbox and close its local SDK resources."""
        renewal_error = await self._stop_renewal(handle.sandbox_id)

        # DELETE is idempotent, so a lost reply can be reconciled. Attempts and
        # backoff share one budget; failure keeps the SDK handle usable for retry.
        try:
            async with asyncio.timeout(self._operations.close_timeout_s):
                await self._kill_with_retry(handle.raw.kill, sandbox_id=handle.sandbox_id)
        except TimeoutError as error:
            failure = opensandbox_failure(
                operation="kill",
                sandbox_id=handle.sandbox_id,
                cause=error,
                reason="OpenSandbox deletion recovery deadline expired; deletion is unconfirmed",
            )
            observe_failure(failure)
            raise failure from error

        close_error: Exception | None = None
        try:
            await self._await_sdk_call(
                handle.raw.close(),
                operation="close",
                sandbox_id=handle.sandbox_id,
                timeout_s=self._operations.close_timeout_s,
            )
        except Exception as e:
            close_error = e
            LOGGER.warning(
                "Timed out or failed while closing local OpenSandbox SDK handle for sandbox %r: %r",
                handle.sandbox_id,
                e,
            )

        if renewal_error is not None:
            raise opensandbox_failure(
                operation="lifetime renewal",
                sandbox_id=handle.sandbox_id,
                failure_kind=PROVIDER_UNAVAILABLE,
                cause=renewal_error,
                reason=f"OpenSandbox lifetime renewal failed for sandbox {handle.sandbox_id!r}",
            ) from renewal_error
        if close_error is not None:
            return
