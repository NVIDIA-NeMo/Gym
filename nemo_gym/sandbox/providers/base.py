# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Provider-facing sandbox protocol."""

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Protocol, get_args, runtime_checkable
from urllib.parse import urlsplit

from nemo_gym.core.failure_kinds import PROVIDER_CREDENTIALS_REJECTED, PROVIDER_REQUEST_REJECTED, FailureStage
from nemo_gym.core.failure_records import FailureBoundary, SandboxFailureDetails
from nemo_gym.core.typed_exceptions import NgFailureEvent, sdk_error_details
from nemo_gym.utils.exception_inspection import error_to_http_status


# How long a provider may spend finding and deleting the sandbox a timed-out create left behind (one list
# and one delete per orphan). A caller that puts its own deadline on a create leaves at least this much room
# above the provider's budget, so the provider can report what it found before the caller gives up.
ORPHAN_REAP_TIMEOUT_S = 60.0


class SandboxStatus(str, Enum):
    """Provider-neutral sandbox lifecycle status."""

    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    ERROR = "error"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class SandboxEndpoint:
    """Provider-neutral route to a long-lived service inside a sandbox.

    ``endpoint`` is an absolute URL. ``headers`` carries provider-required
    authentication or routing headers without exposing the provider's opaque
    handle to callers.
    """

    endpoint: str
    headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint, str) or not self.endpoint.strip():
            raise ValueError("Sandbox endpoint must be a non-empty absolute URL")
        endpoint = self.endpoint.strip()
        parsed = urlsplit(endpoint)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("Sandbox endpoint must be a non-empty absolute URL")
        if not isinstance(self.headers, Mapping):
            raise TypeError("Sandbox endpoint headers must be a mapping")
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(
            self,
            "headers",
            {str(key): str(value) for key, value in self.headers.items()},
        )


@dataclass(frozen=True)
class SandboxResourceAmounts:
    """Provider-neutral quantities: CPU cores, MiB, GiB and GPU count.

    Missing values are unspecified/unknown, never zero. Fractional memory and disk
    preserve observed allocations; gpu_type is a selector rather than an amount.
    """

    cpu: float | None = None
    memory_mib: float | None = None
    disk_gib: float | None = None
    gpu: int | None = None
    gpu_type: str | None = None


@dataclass(frozen=True)
class SandboxResources(SandboxResourceAmounts):
    """Provider-neutral creation request, retaining integer memory/disk inputs."""

    memory_mib: int | None = None
    disk_gib: int | None = None

    @classmethod
    def from_mapping(cls, resources: Mapping[str, Any] | None) -> "SandboxResources":
        if resources is None:
            return cls()
        allowed_keys = set(cls.__dataclass_fields__)
        unknown_keys = set(resources) - allowed_keys
        if unknown_keys:
            unknown = ", ".join(sorted(unknown_keys))
            allowed = ", ".join(sorted(allowed_keys))
            raise ValueError(f"Unknown sandbox resource keys: {unknown}. Expected keys: {allowed}")
        return cls(
            cpu=float(resources["cpu"]) if resources.get("cpu") is not None else None,
            memory_mib=int(resources["memory_mib"]) if resources.get("memory_mib") is not None else None,
            disk_gib=int(resources["disk_gib"]) if resources.get("disk_gib") is not None else None,
            gpu=int(resources["gpu"]) if resources.get("gpu") is not None else None,
            gpu_type=str(resources["gpu_type"]) if resources.get("gpu_type") is not None else None,
        )


# The resources a scheduler compares request against limit for; ``gpu_type`` is a selector, not a quantity.
SCHEDULABLE_RESOURCE_KEYS = ("cpu", "memory_mib", "disk_gib", "gpu")


def clamp_resource_requests(
    requests: Mapping[str, Any] | SandboxResources,
    limits: Mapping[str, Any] | SandboxResources,
) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]]]:
    """Cap each scheduling request at the limit the spec declares for the same key.

    Kubernetes never schedules a pod whose request exceeds its limit, and OpenSandbox reports such a
    sandbox only as "pending allocation", so a request above a task's declared limit must not reach the
    create call. Returns the requests with the offending keys set to their limit, and
    ``{key: (request, limit)}`` for the keys that changed so the caller can log a warning naming them.
    Keys the limits do not declare pass through untouched.
    """
    requested = requests if isinstance(requests, SandboxResources) else SandboxResources.from_mapping(requests)
    limited = limits if isinstance(limits, SandboxResources) else SandboxResources.from_mapping(limits)
    clamped = dict(requests.__dict__ if isinstance(requests, SandboxResources) else requests)
    changed: dict[str, tuple[Any, Any]] = {}
    for key in SCHEDULABLE_RESOURCE_KEYS:
        request, limit = getattr(requested, key), getattr(limited, key)
        if request is None or limit is None or request <= limit:
            continue
        changed[key] = (clamped[key], limit)
        clamped[key] = limit
    return clamped, changed


# Sandboxes that must run together carry this label with a shared placement group: the services of one Compose
# project, or a sandbox and its sidecars. Members reach each other by pod IP and may share storage, so a multi-cell
# front end (cell-router) routes every create with the same value to one cell.
PLACEMENT_GROUP_KEY = "nemo.nvidia.com/placement-group"


def _tcp_ports(ports: object, *, owner: str) -> tuple[int, ...]:
    """Validate a spec's TCP port numbers."""
    if not isinstance(ports, (list, tuple)):
        raise TypeError(f"{owner} ports must be a list or tuple of TCP port numbers")
    normalized: list[int] = []
    for raw_port in ports:
        if isinstance(raw_port, bool) or not isinstance(raw_port, (int, str)):
            raise ValueError(f"Invalid {owner.lower()} TCP port: {raw_port!r}")
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise ValueError(f"Invalid {owner.lower()} TCP port: {raw_port!r}") from exc
        if port < 1 or port > 65535:
            raise ValueError(f"{owner} TCP port must be between 1 and 65535, got {port}")
        if port in normalized:
            raise ValueError(f"Duplicate {owner.lower()} TCP port: {port}")
        normalized.append(port)
    return tuple(normalized)


@dataclass(frozen=True)
class SandboxSidecarSpec:
    """An extra container started with the sandbox from its own image.

    A sidecar that serves the sandbox names its service: ``entrypoint`` starts it and ``ports`` lists the TCP ports
    the sandbox may reach. The provider waits for the ports of a service it started before the create returns, and
    the sandbox reaches no other port of the sidecar where the provider can enforce that. A sidecar that names
    ``ports`` without an ``entrypoint`` starts no service: whoever creates the sandbox starts it afterwards with
    ``AsyncSandbox.sidecar(name).exec`` and waits for it. A sidecar without ``ports`` is one the sandbox may not
    reach, such as a grader; run commands in it the same way.
    The sidecar has its own filesystem; how the sandbox reaches it over the network is provider-specific.
    """

    name: str
    image: str
    env: dict[str, str] = field(default_factory=dict)
    resources: SandboxResources | Mapping[str, Any] = field(default_factory=SandboxResources)
    # Provider-specific options for this sidecar alone; a provider refuses an option it cannot apply.
    provider_options: dict[str, Any] = field(default_factory=dict)
    # The command that starts the sidecar's service, run without a shell. Without one the sidecar idles.
    entrypoint: list[str] | None = None
    # The TCP ports of the sidecar's service that the sandbox may reach.
    ports: tuple[int, ...] | list[int] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.name or not self.image:
            raise ValueError("A sandbox sidecar needs a name and an image")
        if not isinstance(self.resources, SandboxResources):
            object.__setattr__(self, "resources", SandboxResources.from_mapping(self.resources))
        object.__setattr__(self, "ports", _tcp_ports(self.ports, owner="Sandbox sidecar"))


@dataclass(frozen=True)
class SandboxSpec:
    """Sandbox creation request."""

    image: str | None = None
    ttl_s: int | float | None = None
    ready_timeout_s: int | float | None = None
    workdir: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    # Uploaded at startup, keyed by remote path.
    # A str is written as UTF-8 text and bytes are written unchanged, so binary files such as images fit too.
    files: dict[str, str | bytes] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
    resources: SandboxResources | Mapping[str, Any] = field(default_factory=SandboxResources)
    entrypoint: list[str] | None = None
    provider_options: dict[str, Any] = field(default_factory=dict)
    ports: tuple[int, ...] | list[int] = field(default_factory=tuple)
    # Extra containers started with the sandbox (mappings are accepted); needs a provider that
    # implements `SupportsSandboxSidecars`.
    sidecars: tuple[SandboxSidecarSpec, ...] | list[SandboxSidecarSpec | Mapping[str, Any]] = field(
        default_factory=tuple
    )
    # The user commands run as when an exec names none (a Dockerfile's final ``USER``). Providers that
    # cannot set a container default apply it per exec through the sandbox facade.
    user: str | int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.resources, SandboxResources):
            object.__setattr__(self, "resources", SandboxResources.from_mapping(self.resources))
        if not isinstance(self.sidecars, (list, tuple)):
            raise TypeError("Sandbox sidecars must be a list or tuple of sidecar specs or mappings")
        sidecars = tuple(
            sidecar if isinstance(sidecar, SandboxSidecarSpec) else SandboxSidecarSpec(**sidecar)
            for sidecar in self.sidecars
        )
        if len({sidecar.name for sidecar in sidecars}) != len(sidecars):
            raise ValueError("Sandbox sidecar names must be unique")
        object.__setattr__(self, "sidecars", sidecars)
        object.__setattr__(self, "ports", _tcp_ports(self.ports, owner="Sandbox"))


@dataclass
class SandboxHandle:
    """Provider-neutral handle to a created sandbox.

    ``raw`` is provider-owned opaque state. Public code should pass it back to
    the provider through this handle rather than inspecting or mutating it
    directly.
    """

    sandbox_id: str
    provider_name: str
    raw: Any


@dataclass(frozen=True)
class SandboxExecResult:
    """Provider-neutral process execution result.

    ``return_code`` is the process exit code when the sandbox actually ran the
    command. Providers may use a non-process sentinel with ``error_type`` set
    when the sandbox runtime reports an execution failure without a process
    exit code.

    ``error_type="user_switch_unavailable"`` means the provider confirmed that
    credential switching prevented process launch. Helpers that allow the image's
    default user can choose that branch without reporting a failure event.
    """

    stdout: str | None
    stderr: str | None
    return_code: int
    error_type: str | None = None


ExecResult = SandboxExecResult


@dataclass(frozen=True)
class SandboxPtySpec:
    """Interactive PTY session request.

    ``command`` runs under the backend's interactive shell; ``None`` spawns the
    shell itself. Backends without native env/user support may rewrite the
    command (mirroring ``exec()``'s user rewrite) and must raise ``ValueError``
    for values they cannot honor. ``pty=False`` selects pipe mode: no TTY,
    stdout and stderr delivered as separate streams, ``rows``/``cols`` ignored.
    Backends that cannot size a terminal at spawn apply ``rows``/``cols`` as
    soon as it connects, so a ``command`` reading the size immediately may
    observe the backend default.
    """

    command: str | None = None
    cwd: str | None = None
    env: dict[str, str] | None = None
    rows: int = 24
    cols: int = 80
    user: str | int | None = None
    pty: bool = True


class SandboxPtyError(RuntimeError):
    """Raised when a PTY session fails outside normal process exit."""


class SandboxExecArgvUnsupportedError(NotImplementedError):
    """Raised before anything runs when an ``exec`` argument list cannot run without a shell.

    The provider lacks ``SupportsSandboxExecArgv``, or it cannot honor this call's options without a shell (a
    ``user`` it switches to only through ``su``, say). The list is never joined into shell text instead.
    """


def sandbox_credentials_rejected(
    error: BaseException,
    *,
    operation: str,
    details: SandboxFailureDetails | None = None,
    stage: FailureStage | None = None,
    sdk_message: str | None = None,
) -> NgFailureEvent | None:
    """A sandbox-boundary failure for an observed HTTP 401/403, caused by ``error``; else ``None``.

    The kind comes from the status only, never from the error's text. ``sdk_message`` is the diagnostic
    the caller selected for the provider's SDK (see ``sdk_error_details``).
    """
    status = error_to_http_status(error)
    if status not in (401, 403):
        return None
    rejected = NgFailureEvent(
        boundary=FailureBoundary.SANDBOX,
        failure_kind=PROVIDER_CREDENTIALS_REJECTED,
        details=details,
        failure_reason=f"Sandbox provider refused the credentials (HTTP {status})",
        operation=operation,
        stage=stage,
        http_status=status,
        foreign_error=sdk_error_details(error, message=sdk_message),
    )
    rejected.__cause__ = error
    return rejected


def sandbox_request_rejected(error: BaseException) -> NgFailureEvent | None:
    """``error`` when it is a provider's typed refusal of the sandbox request itself; else ``None``.

    The provider decides the kind (see ``PROVIDER_REQUEST_REJECTED``); the same request is refused again.
    """
    if isinstance(error, NgFailureEvent) and error.failure_kind == PROVIDER_REQUEST_REJECTED:
        return error
    return None


class SandboxProviderOptionTypeError(TypeError):
    """A provider rejected the type of an option in a sandbox spec."""


class SandboxCreateError(RuntimeError):
    """Raised when a provider cannot create a sandbox."""


class SandboxCreateVerificationError(SandboxCreateError):
    """Raised when a newly-created sandbox fails provider readiness checks."""


class SandboxSnapshotError(RuntimeError):
    """Raised when a provider cannot complete an operation on a snapshot; ``snapshot_id`` names it when known.

    The base of every snapshot error, so ``except SandboxSnapshotError`` handles any snapshot failure.
    """

    def __init__(self, message: str, *, snapshot_id: str | None = None) -> None:
        super().__init__(message)
        self.snapshot_id = snapshot_id


class SandboxSnapshotNotFoundError(SandboxSnapshotError, LookupError):
    """Raised when a provider has no snapshot with the requested id.

    The snapshot may be deleted, or not yet visible on every replica of a snapshot store that is not fully shared.
    """


class SandboxSnapshotFailedError(SandboxSnapshotError):
    """Raised when a snapshot failed on the provider or did not become ready in time; it cannot create sandboxes."""


class SandboxSnapshotInUseError(SandboxSnapshotError):
    """Raised when a provider refuses to delete a snapshot because something still uses it."""


NetworkRule = Literal["inherit", "no_network", "model_only", "model_and_tools", "hosts_only"]
"""The egress rule a sandbox starts with.

``inherit`` keeps the provider's default. ``no_network`` allows no egress. ``model_only`` allows the model server,
``model_and_tools`` the model server and the tool servers, and ``hosts_only`` only the hosts listed for the sandbox.
Every restricted rule also allows the listed hosts.
"""
NETWORK_RULES: frozenset[NetworkRule] = frozenset(get_args(NetworkRule))

# What a snapshot of a sandbox can keep.
SnapshotContent = Literal["files", "processes"]
Reconnect = Literal["always", "same_host", "never"]


@dataclass(frozen=True)
class SandboxCapabilities:
    """What a provider class can do beyond start, commands, file transfer and stop, declared as its ``capabilities``
    class attribute.

    Read it with :func:`provider_capabilities`, which also answers for a provider that declares none. Every owner,
    typed config, ``OwnedSandboxes``, ``borrow()``, stop and shutdown sweep works on every provider. These capabilities
    are needed only by servers that use them, which are refused as early as they can be known.

    Attributes:
        snapshot_keeps: What a snapshot of a sandbox keeps; empty when the provider takes no snapshots. With
            ``"processes"``, a snapshot saves memory and running processes, and a sandbox created from it
            continues them.
        network_rules: The egress rules the provider can apply at creation (see :data:`NetworkRule`). A provider
            that lists any rule besides ``inherit`` implements :class:`SupportsSandboxNetworkRules`.
        reconnect: Where another process can connect to a sandbox by its descriptor, which lending needs:
            ``always``, only on the ``same_host`` (and as the same user, or through the same Docker daemon), or
            ``never``.
        cancelled_create_hold_s: How long a create may keep running after its caller cancels it, finishing a
            request it already sent and removing what that made rather than leaving a sandbox nobody holds, as the
            provider class and its deployment config set it; ``None`` when nothing bounds it. A caller that cancels
            a create on its own deadline and still needs time afterwards reserves this too. ``0`` means the provider
            declares no hold (OpenSandbox does not yet declare the up to ``ORPHAN_REAP_TIMEOUT_S`` it spends reaping
            an orphaned create). The value does not count a wait for a command slot that other work on the same
            provider instance holds.
    """

    snapshot_keeps: frozenset[SnapshotContent] = frozenset()
    network_rules: frozenset[NetworkRule] = frozenset({"inherit"})
    reconnect: Reconnect = "always"
    cancelled_create_hold_s: float | None = 0.0


def provider_capabilities(provider: object, *, config: Mapping[str, Any] | None = None) -> SandboxCapabilities:
    """The provider's effective capabilities, resolved from its deployment config when checking a class at startup."""
    if config is not None and isinstance(provider, type):
        resolve = getattr(provider, "capabilities_for_config", None)
        if resolve is not None:
            return resolve(config)
    capabilities = getattr(provider, "capabilities", None)
    return capabilities if isinstance(capabilities, SandboxCapabilities) else SandboxCapabilities()


@dataclass(frozen=True)
class SandboxSnapshotInfo:
    """One snapshot in a provider's listing.

    ``name`` is the name the snapshot was taken with, and ``None`` only for one taken without a name. ``state`` is
    the provider's own lifecycle word, lowercased, and ``sandbox_id`` the sandbox the snapshot was taken from;
    either is ``None`` when the provider does not report it.
    """

    snapshot_id: str
    name: str | None
    state: str | None = None
    sandbox_id: str | None = None


class SandboxProvider(Protocol):
    """Runtime/infra provider contract used by the public sandbox API."""

    name: str

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        """Create a ready sandbox and return a provider-neutral handle.

        Providers must return only after the sandbox is healthy enough to run
        commands and transfer files. New and migrated providers must report allocation
        and readiness failures as ``NgFailureEvent`` with ``boundary="sandbox"`` and a registered kind.
        Providers awaiting migration still expose creation exceptions; see the
        sandbox documentation's required provider migrations.
        """
        ...

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        """Run a command inside a sandbox.

        ``command`` is shell text. Only a provider that implements ``SupportsSandboxExecArgv`` also takes a list of
        strings, declared there; ``AsyncSandbox.exec`` passes a list to no other provider.
        """
        ...

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        """Upload one local file into a sandbox."""
        ...

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        """Download one sandbox file to the local filesystem."""
        ...

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        """Return the current sandbox lifecycle status."""
        ...

    async def close(self, handle: SandboxHandle) -> None:
        """End the sandbox lifecycle and close provider resources for it."""
        ...

    async def aclose(self) -> None:
        """Close provider-scoped resources such as SDK clients."""
        ...


@runtime_checkable
class SupportsSandboxNetworkRules(Protocol):
    """A provider that applies egress rules besides ``inherit`` when it creates a sandbox."""

    def network_options(
        self, rule: NetworkRule, hosts: Sequence[str], provider_options: Mapping[str, Any]
    ) -> dict[str, Any]:
        """``provider_options`` with ``rule`` applied, allowing ``hosts``; only called for a rule it declares.

        ``hosts`` are host names or addresses a sandbox on this provider can reach, already resolved by the owner.
        """
        ...


@runtime_checkable
class SupportsSandboxBackgroundServices(Protocol):
    """Optional execution override for services needed by a later command."""

    async def exec_with_background_services(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult: ...


@runtime_checkable
class SupportsSandboxExecScopedProcesses(Protocol):
    """Optional: processes cannot outlive the exec that started them, and the provider can prove it.

    ``exec_processes_terminated`` returns True only when no process started by any
    exec of the sandbox can still run: every exec has returned, none is queued or
    starting, and every process tree an exec started is gone. A caller that lost
    track of a command it started can then confirm from the provider side that
    nothing of it is left.
    """

    async def exec_processes_terminated(self, handle: SandboxHandle) -> bool: ...


@runtime_checkable
class SupportsSandboxDetachedExec(Protocol):
    """Optional provider capability: start a command that keeps running after the call returns.

    ``exec_detached`` returns once the command has started, without waiting for it to end, and the running command
    holds none of the provider's command capacity (such as Docker's ``exec.concurrency``). The command ends by itself
    or with the sandbox; its output is discarded unless it redirects it. The result reports whether the command could
    be started, never how it ends. ``cwd``, ``env`` and ``user`` apply as they do in ``exec``. The Compose adapter
    starts each service this way where the provider can, so that running services cannot take the capacity their
    startup checks need; elsewhere a service's exec stays attached for the service's lifetime.
    """

    async def exec_detached(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult: ...


@runtime_checkable
class SupportsSandboxExecArgv(Protocol):
    """Optional provider capability: ``exec`` runs an argument list without a shell.

    Such a provider's ``exec`` takes ``command`` as shell text or as a list of strings, and runs a list as the
    process's argv with no shell in between, as ``SupportsSandboxSidecars.sidecar_exec`` does because sidecar images
    can be distroless. ``AsyncSandbox.exec`` hands a list only to a provider whose ``exec_takes_argv()`` is true and
    raises ``SandboxExecArgvUnsupportedError`` for any other. The provider may still refuse one call with that error,
    before anything runs, when an option such as ``user`` would need a shell; it never joins the list into shell text.
    """

    def exec_takes_argv(self) -> bool: ...

    async def exec(
        self,
        handle: SandboxHandle,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult: ...


@runtime_checkable
class SupportsSandboxNetwork(Protocol):
    """Optional direct networking between sandboxes, preserving service ports."""

    def validate_networking(self) -> None: ...

    async def network_address(self, handle: SandboxHandle) -> str: ...

    async def set_hosts(self, handle: SandboxHandle, hosts: Mapping[str, str]) -> None: ...


@runtime_checkable
class SupportsSandboxRuntimeRequirements(Protocol):
    """Optional validation and setup of task-declared runtime requirements."""

    def validate_runtime_requirements(
        self, *, cap_add: tuple[str, ...], shm_size: int | None
    ) -> dict[str, str] | None:
        """Validate support and return any required create-time metadata."""
        ...

    async def configure_runtime(
        self, handle: SandboxHandle, *, cap_add: tuple[str, ...], shm_size: int | None
    ) -> None: ...


@runtime_checkable
class SupportsSandboxPortForwarding(Protocol):
    """Optional loopback TCP forwarding, running until cancellation."""

    def validate_port_forwarding(self) -> None: ...

    async def forward_ports(
        self, handle: SandboxHandle, target_address: str, ports: tuple[int, ...], *, ready_file: str
    ) -> None: ...


@runtime_checkable
class SupportsSandboxSharedStorage(Protocol):
    """Optional shared filesystem provisioned by the operator's provider config.

    ``shared_volume_options`` returns provider options containing a ``volumes``
    list of opaque mount descriptors. Collections concatenate these lists.
    ``source`` is relative to the configured shared root; ``None`` mounts that
    root for initialization and cleanup. Metadata supplies placement settings.
    """

    def shared_volume_options(self, source: str | None, target: str, *, read_only: bool = False) -> dict[str, Any]: ...

    def shared_volume_metadata(self) -> dict[str, str]: ...


# The per-service container settings a Compose file may declare behind ``SupportsSandboxServiceOptions``.
COMPOSE_SERVICE_OPTION_FIELDS = frozenset({"tmpfs", "ulimits", "sysctls", "security_opt"})


@runtime_checkable
class SupportsSandboxServiceOptions(Protocol):
    """Optional container settings a Compose service declares: ``tmpfs``, ``ulimits``, ``sysctls``, ``security_opt``.

    ``SERVICE_OPTION_FIELDS`` names the subset the provider can apply; it is a class attribute so prepare
    can check a task against a provider by name, without instantiating it. ``service_options`` returns
    the ``provider_options`` that apply the given values at create time (an empty mapping when none are
    given) and raises ``ValueError`` for a value it cannot express.
    """

    SERVICE_OPTION_FIELDS: frozenset[str]

    def service_options(
        self,
        *,
        tmpfs: tuple[str, ...] = (),
        ulimits: Mapping[str, Any] | None = None,
        sysctls: Mapping[str, str] | None = None,
        security_opt: tuple[str, ...] = (),
    ) -> dict[str, Any]: ...


@runtime_checkable
class SupportsSandboxExecAsAnyUser(Protocol):
    """Optional provider capability: ``exec`` runs a command as the user it names, root included, whatever user the
    sandbox's image runs as.

    Docker sets the user of each ``docker exec`` from outside the container. A provider that switches users inside
    the sandbox (``su``) can only do so from root, so in a sandbox whose image runs as a non-root user its commands
    run as that user. ``EXEC_AS_ANY_USER`` is a class attribute, ``True``, so prepare can read it by provider name
    without instantiating the provider (``provider_execs_as_any_user``). A Compose sidecar whose image runs as a
    non-root user keeps its ``user`` and its hosts-file entries on such a provider; on others it stays on its image's
    user without host injection (``nemo_gym.sandbox.compose_config.adapt_non_root_sidecars``).
    """

    EXEC_AS_ANY_USER: bool


@runtime_checkable
class SupportsSandboxPullPolicy(Protocol):
    """Optional per-sandbox image pull policy: ``always``, ``missing`` or ``never`` (Compose's ``pull_policy``).

    ``pull_policy_options`` returns the ``provider_options`` that apply it at create time. A provider
    without this capability leaves the pull behaviour to the deployment's default.
    """

    def pull_policy_options(self, policy: str) -> dict[str, Any]: ...


@runtime_checkable
class SupportsSandboxIndependentUploads(Protocol):
    """Optional provider capability: a file upload never waits for capacity that running commands hold.

    A provider that bounds its concurrent operations with one limit shared by commands and file transfers
    (CLI slots, worker threads, pooled connections) cannot promise this: once long-running commands hold every
    slot, an upload waits until one of them ends. ``SandboxSession.expire`` needs it to stop a running harness,
    because the stop is a file the harness's supervisor watches for. The answer may depend on configuration.
    """

    def uploads_independent_of_execs(self) -> bool: ...


@runtime_checkable
class SupportsSandboxToolSidecarAttestation(Protocol):
    """Resolve a Resources tool host from the live backend's group membership and service binding.

    Implementations must check the named sidecar and its tool port independently of the borrower's serialized
    descriptor. Return the HTTP origin reserved for that sidecar in the main container's network namespace,
    or None if the binding cannot be established.
    """

    async def attested_tool_sidecar_url(self, handle: SandboxHandle, sidecar: str) -> str | None: ...


@runtime_checkable
class SupportsSandboxEndpoint(Protocol):
    """Optional provider capability for resolving declared service ports."""

    async def endpoint(self, handle: SandboxHandle, port: int) -> SandboxEndpoint:
        """Resolve a declared service port to a caller-reachable endpoint."""
        ...


@runtime_checkable
class SupportsSandboxSidecars(Protocol):
    """Optional provider capability to run sidecar containers next to the sandbox.

    The provider creates the sidecars declared in ``SandboxSpec.sidecars`` together with the sandbox, then runs
    commands in them and reads files from them through these calls. Commands run as an argv without a shell,
    because sidecar images can be distroless.
    """

    async def sidecar_exec(
        self,
        handle: SandboxHandle,
        sidecar: str,
        argv: list[str],
        *,
        timeout_s: int | float,
        on_stdout: Callable[[str], None] | None = None,
    ) -> SandboxExecResult:
        """Run ``argv`` in ``sidecar``; ``on_stdout`` receives stdout text as it arrives, for long-running services."""
        ...

    async def download_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: str, target_path: Path
    ) -> None:
        """Download one file from ``sidecar`` to the local filesystem."""
        ...

    def sidecar_host(self, handle: SandboxHandle, sidecar: str) -> str:
        """The host name or address at which the sandbox reaches ``sidecar``'s ports; it need not resolve elsewhere."""
        ...


@runtime_checkable
class SupportsSandboxSidecarUpload(Protocol):
    """Optional upload into a provider's sidecars, for a caller that stages files there."""

    async def upload_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: Path, target_path: str
    ) -> None:
        """Upload one local file into ``sidecar``, for example a service's runtime or its configuration."""
        ...


@runtime_checkable
class SupportsSandboxPauseResume(Protocol):
    """Optional provider capability to pause and resume a sandbox.

    What survives a pause beyond the filesystem is backend-specific.
    """

    async def pause(self, handle: SandboxHandle) -> None:
        """Pause a sandbox while preserving its state."""
        ...

    async def resume(self, handle: SandboxHandle) -> None:
        """Resume a paused sandbox and refresh its handle."""
        ...


@runtime_checkable
class SupportsSandboxSnapshot(Protocol):
    """Optional provider capability to snapshot a running sandbox into a durable, independent copy.

    A snapshot is a restore point: ``create_from_snapshot`` builds a new sandbox from it, however the source sandbox
    changed or ended since. Deleting the source sandbox leaves the snapshot; only ``delete_snapshot`` removes it.

    A provider must keep the name a snapshot is taken with and return it from ``list_snapshots``. A caller finds
    its snapshots again by name: a sandbox checkpointer lists them by a name prefix to delete the ones it has no
    other record of, and those are never deleted on a provider that drops the name, with no error to show for it.

    What a snapshot keeps depends on the provider, which declares it as ``capabilities.snapshot_keeps``
    (:class:`SandboxCapabilities`); read it with ``provider_capabilities(provider).snapshot_keeps``. A provider whose
    snapshots save memory and running processes, so that a sandbox created from one continues them, declares
    ``"processes"`` beside ``"files"``.
    """

    async def snapshot(self, handle: SandboxHandle, *, name: str | None = None) -> str:
        """Start a snapshot of the sandbox and return its id at once; it may not be usable yet.

        ``name``, when given, is stored with the snapshot and is the name ``list_snapshots`` matches and returns.
        """
        ...

    async def wait_snapshot_ready(self, snapshot_id: str) -> None:
        """Return once the snapshot can create sandboxes.

        Raises ``SandboxSnapshotFailedError`` when the snapshot failed or is not ready in time, and
        ``SandboxSnapshotNotFoundError`` when the provider has no snapshot ``snapshot_id``.
        """
        ...

    async def delete_snapshot(self, snapshot_id: str) -> None:
        """Delete a snapshot; a snapshot the provider confirms is already gone is not an error.

        Raises ``SandboxSnapshotInUseError`` when the provider refuses because something still uses the snapshot,
        and ``SandboxSnapshotError`` when the delete fails otherwise.
        """
        ...

    async def list_snapshots(self, prefix: str) -> list[SandboxSnapshotInfo]:
        """Every snapshot whose name starts with ``prefix``, each with the name it was taken with.

        Raises ``SandboxSnapshotError`` if the listing fails; never returns a partial listing.
        """
        ...

    async def create_from_snapshot(self, snapshot_id: str, spec: SandboxSpec) -> SandboxHandle:
        """Create a sandbox from a snapshot in place of ``spec``'s image, with the rest of ``spec``.

        Raises ``SandboxSnapshotNotFoundError`` when the provider has no snapshot ``snapshot_id``.
        """
        ...


@runtime_checkable
class SupportsSandboxCheckpointPolling(Protocol):
    """Optional scoped speed-up of command completion checks while a harness is stopped for a checkpoint."""

    def checkpoint_exec_polling(self, handle: SandboxHandle) -> AbstractContextManager[None]:
        """Wake pending command polls of the sandbox and poll them often until the scope exits."""
        ...


@runtime_checkable
class SupportsSandboxParkedPolling(Protocol):
    """Optional scoped hold of command completion checks while a harness in the sandbox is paused for a checkpoint."""

    def parked_exec_polling(self, handle: SandboxHandle) -> AbstractContextManager[None]:
        """Hold pending command polls of the sandbox without asking it, and ask again once the scope exits."""
        ...


@runtime_checkable
class SandboxPtySession(Protocol):
    """One live interactive terminal. Async context manager; exit closes it."""

    session_id: str

    @property
    def closed(self) -> bool:
        """Whether ``close()`` has run; a closed session cannot run commands."""
        ...

    mode: str | None
    """``"pty"`` or ``"pipe"`` once connected, ``None`` before that. Only pipe
    mode splits stderr; in PTY mode all output arrives through ``read()``."""

    async def read(self, *, timeout_s: float | None = None) -> bytes:
        """Return the next output chunk (all terminal output in PTY mode;
        stdout only in pipe mode). ``b""`` means the process exited and the
        stream is drained. Raises ``TimeoutError`` when this wait expires;
        that alone does not mean the command failed. Report session death as
        ``NgFailureEvent``; providers awaiting migration use ``SandboxPtyError``.
        """
        ...

    async def read_stderr(self, *, timeout_s: float | None = None) -> bytes:
        """Return the next stderr chunk. Only pipe mode (``pty=False``)
        carries stderr separately; in PTY mode this stream is empty and
        returns ``b""`` once the process exits. Same timeout/error semantics
        as ``read()``.
        """
        ...

    def __aiter__(self) -> AsyncIterator[bytes]:
        """Yield output chunks until EOF."""
        ...

    async def write(self, data: bytes) -> None:
        """Send raw bytes to the terminal's stdin."""
        ...

    async def resize(self, rows: int, cols: int) -> None:
        """Resize the terminal."""
        ...

    async def send_signal(self, signal: str) -> None:
        """Deliver a named signal, e.g. ``"SIGTERM"``, to the session's process
        group. Interactive shells run foreground jobs in their own group, so
        signals reliably reach the process only for command sessions; whether
        ``SIGINT`` interrupts at all also depends on the sandbox runtime's
        inherited signal dispositions.
        """
        ...

    async def wait_exit(self, *, timeout_s: float | None = None) -> int:
        """Block until the process exits and return its exit code.

        Raises ``TimeoutError`` when this wait expires; that alone does not mean
        the command failed. Session failures follow the same contract as ``read``.
        """
        ...

    async def run_detached(self, command: str, *, poll_interval_s: float = 15.0) -> tuple[bytes, int | None]:
        """Run one command holding the transport only for brief completion
        polls; returns ``(merged output, exit code or None)``. The server
        retains a bounded window of output between polls, and exceeding it
        raises rather than returning truncated output."""
        ...

    async def close(self) -> None:
        """Idempotent: release local resources; a session this client created
        is also ended, while an attached one is merely detached and lives on
        for its owner."""
        ...

    async def __aenter__(self) -> "SandboxPtySession": ...

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...


@runtime_checkable
class SupportsSandboxPty(Protocol):
    """Optional provider capability: interactive PTY sessions."""

    async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> SandboxPtySession:
        """Open an interactive terminal inside a sandbox."""
        ...


@runtime_checkable
class SupportsSandboxPtyAttach(Protocol):
    """Optional provider capability: re-attach to a PTY session by id.

    Separate from ``SupportsSandboxPty`` because it requires sessions that live
    in the sandbox rather than in the client, so a provider may offer terminals
    without offering re-attach.
    """

    async def attach_pty(
        self,
        handle: SandboxHandle,
        session_id: str,
        *,
        takeover: bool = True,
        since: int | None = None,
    ) -> SandboxPtySession:
        """Re-attach to an existing session by id.

        ``takeover`` evicts the current holder, whose session then fails with
        ``SandboxPtyError``; without it, attaching to a held session fails.
        ``since`` is a byte offset into the session's retained output to replay
        before live output (``0`` replays everything still retained).
        """
        ...


@runtime_checkable
class ConnectableProvider(Protocol):
    """Optional capability: rebuild a handle in another process from a descriptor.

    Providers whose sandboxes are reachable by id (external control plane, e.g.
    OpenSandbox and Fargate, and the sandbox server's remote provider) implement
    this. A provider that does not implement it can only be shared by fronting it
    with a sandbox server. Membership is checked with ``isinstance`` because the
    protocol is ``runtime_checkable``.
    """

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        """Return a JSON-serializable descriptor that ``connect`` can rebuild a
        handle from. ``scope`` is honored by providers that mint leases (the
        remote provider) and ignored by the rest."""
        ...

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        """Rebuild a live handle in this process from a descriptor."""
        ...
