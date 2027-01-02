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
"""Process-global nemo-lens telemetry lifecycle for NeMo Gym.

Gym's process model is the thing this module exists to handle. Megatron-LM is one
process tree and NeMo-RL is a Ray driver plus actors, but a Gym run is **N independent
FastAPI processes** — a resources server, a model server, an agent server, sometimes more
— spawned by a CLI supervisor via ``Popen``, each with its own interpreter. There is no
shared memory and no parent handle to inherit: the only thing that crosses the boundary
is the environment.

So there are two entry points:

* :func:`configure_telemetry_env` — called once in the **supervisor** (``gym env
  start`` / ``gym env test``) before any server is spawned. It translates the
  ``telemetry:`` config block into ``NEMO_GYM_OTEL_*`` env vars with ``setdefault``, so
  every server process it spawns resolves the same settings, and any env var the user set
  by hand still wins.
* :func:`init_telemetry` — called once inside **each** server process, from
  ``SimpleServer.run_webserver``. It reads that propagated environment and builds this
  process's providers.

nemo-lens allows one ``setup_telemetry`` per process. When something else in the process
already called it — NeMo-RL, when Gym runs inside an RL job — :func:`init_telemetry`
reuses those providers instead of failing, and leaves their shutdown to their owner.

Importing this module never requires nemo-lens: every lens import is function-local and
guarded. With lens absent, or ``enabled: false``, the init functions return ``None`` and
every instrumentation site stays a no-op through :mod:`nemo_gym.telemetry._fallbacks`.
"""

import logging
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Optional, Union
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

from nemo_gym.telemetry.config import MemoryProfilingConfig, TelemetryConfig


if TYPE_CHECKING:
    from nemo.lens import TelemetryHandle


logger = logging.getLogger(__name__)

#: Process-global handle. One per process; ``None`` when lens is absent or telemetry is
#: disabled. Guarded by ``_INITIALISED`` rather than by a ``None`` check so that a
#: disabled run does not retry the whole setup on every call. ``_INIT_LOCK`` makes the
#: check-and-set atomic: without it, two threads can both observe ``_INITIALISED is
#: False`` before either sets it and both call ``setup_telemetry``, which nemo-lens
#: raises on for a second call in the same process.
_TELEMETRY_HANDLE: Optional["TelemetryHandle"] = None
_METRICS_EXPORTING = False
_TRACES_EXPORTING = False
_INITIALISED = False
#: False when ``_TELEMETRY_HANDLE`` wraps providers another library set up in this
#: process. Shutting those down would end that library's telemetry too.
_OWNS_PROVIDERS = False
_INIT_LOCK = threading.Lock()
_LOG_PROVIDER = None
_SHUTDOWN: tuple["TelemetryHandle", threading.Thread] | None = None

#: ``NemoLensConfig.from_env`` reads ``NEMO_GYM_OTEL_<KEY>`` first, then ``NEMO_LENS_<KEY>``.
#: The fallback is what makes the documented ``NEMO_LENS_ENABLED=1`` work unchanged.
_OTEL_PREFIX = "NEMO_GYM_OTEL"
_OTEL_FALLBACK_PREFIX = "NEMO_LENS"

#: Standard OTel env vars, read unprefixed by lens.
_SERVICE_NAME_ENV = "OTEL_SERVICE_NAME"

#: Top-level key of the telemetry block in a Gym config. Registered in
#: ``nemo_gym.config.global_config.NEMO_GYM_RESERVED_TOP_LEVEL_KEYS`` so the config parser does
#: not mistake it for a server instance definition.
TELEMETRY_KEY_NAME = "telemetry"

#: ``TelemetryConfig`` field -> env var. Consumed by :func:`configure_telemetry_env`, the
#: function that actually connects a ``telemetry:`` YAML block (or any other
#: ``TelemetryConfig``) to these env vars via ``setdefault`` — a user does not set them by
#: hand. ``service_name`` is handled separately because it maps to the standard unprefixed
#: ``OTEL_SERVICE_NAME``, and the Gym-owned ``service_name_per_server`` flag is not a lens
#: config field.
_ENV_FIELD_MAP = {
    "enabled": f"{_OTEL_PREFIX}_ENABLED",
    "span_groups": f"{_OTEL_PREFIX}_SPAN_GROUPS",
    "traces_enabled": f"{_OTEL_PREFIX}_TRACES_ENABLED",
    "metrics_enabled": f"{_OTEL_PREFIX}_METRICS_ENABLED",
    "logs_enabled": f"{_OTEL_PREFIX}_LOGS_ENABLED",
    "exporter": f"{_OTEL_PREFIX}_EXPORTER",
    "run_id": f"{_OTEL_PREFIX}_RUN_ID",
    # Gym-owned flag, read back by init_telemetry rather than by lens.
    "service_name_per_server": f"{_OTEL_PREFIX}_SERVICE_NAME_PER_SERVER",
    "sandbox_resource_sample_interval_seconds": f"{_OTEL_PREFIX}_SANDBOX_RESOURCE_SAMPLE_INTERVAL_SECONDS",
}

#: The ``_ENV_FIELD_MAP`` fields that nemo-lens itself reads, each with a ``NEMO_LENS_<KEY>`` fallback.
#: Exporting one of them as ``NEMO_GYM_OTEL_<KEY>`` would shadow that fallback.
_LENS_FIELDS = frozenset({"span_groups", "traces_enabled", "metrics_enabled", "logs_enabled", "exporter", "run_id"})

_EVENT_LOOP_ENV_FIELD_MAP = {
    "event_loop_sample_interval_seconds": f"{_OTEL_PREFIX}_EVENT_LOOP_SAMPLE_INTERVAL_SECONDS",
    "event_loop_task_count": f"{_OTEL_PREFIX}_EVENT_LOOP_TASK_COUNT",
}

_MEMORY_PROFILING_ENV_FIELD_MAP = {
    "enabled": f"{_OTEL_PREFIX}_MEMORY_PROFILING_ENABLED",
    "interval_seconds": f"{_OTEL_PREFIX}_MEMORY_PROFILING_INTERVAL_SECONDS",
}

#: OTLP destination fields -> the standard (unprefixed) OTel SDK env vars they configure.
#: Kept separate from _ENV_FIELD_MAP because these read back through the SDK itself, not
#: through nemo-lens's NEMO_GYM_OTEL_*/NEMO_LENS_* prefix scheme.
_OTLP_ENV_FIELD_MAP = {
    "otlp_endpoint": "OTEL_EXPORTER_OTLP_ENDPOINT",
    "otlp_protocol": "OTEL_EXPORTER_OTLP_PROTOCOL",
    "otlp_headers": "OTEL_EXPORTER_OTLP_HEADERS",
}

_TRUTHY = ("1", "true", "yes", "on")


def _lens_fallback_name(env_name: str) -> str:
    """The ``NEMO_LENS_*`` fallback for Gym's ``NEMO_GYM_OTEL_*`` *env_name*."""
    return _OTEL_FALLBACK_PREFIX + env_name.removeprefix(_OTEL_PREFIX)


def _same_setting(config_value: Any, env_value: str) -> bool:
    """Whether *env_value* asks for the same setting as *config_value*."""
    if isinstance(config_value, bool):
        return (env_value.lower() in _TRUTHY) == config_value
    return env_value == str(config_value)


def _env_flag(name: str, default: bool) -> bool:
    """Read a Gym-owned boolean env var, tolerating an unset or blank value."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in _TRUTHY


def is_telemetry_env_enabled() -> bool:
    """True when telemetry is switched on in this process's environment.

    Cheap enough to call before doing setup work, and importantly it does not import
    nemo-lens — a process with telemetry off never pays for the lens import at all.
    """
    for prefix in (_OTEL_PREFIX, _OTEL_FALLBACK_PREFIX):
        raw = os.environ.get(f"{prefix}_ENABLED", "").strip().lower()
        if raw:
            return raw in _TRUTHY
    return False


#: Standard OTel SDK settings that carry no credential: the service identity, where and how to export, and sampling.
_OTEL_SDK_SETTINGS = (
    _SERVICE_NAME_ENV,
    "OTEL_RESOURCE_ATTRIBUTES",
    "OTEL_PROPAGATORS",
    "OTEL_TRACES_SAMPLER",
    "OTEL_TRACES_SAMPLER_ARG",
    *(
        f"OTEL_EXPORTER_OTLP{signal}_{setting}"
        for signal in ("", "_TRACES", "_METRICS", "_LOGS")
        for setting in ("ENDPOINT", "PROTOCOL")
    ),
)

#: The settings :func:`telemetry_env` hands to a server in another container: Gym's own, each with its
#: ``NEMO_LENS_*`` fallback, and the SDK settings above. Tokens, keys, exporter headers and certificates are not
#: among them, because task code can read that container's environment.
_FORWARDED_TELEMETRY_ENV = frozenset(
    {
        *(
            name
            for field_map in (_ENV_FIELD_MAP, _EVENT_LOOP_ENV_FIELD_MAP, _MEMORY_PROFILING_ENV_FIELD_MAP)
            for gym_name in field_map.values()
            for name in (gym_name, _lens_fallback_name(gym_name))
        ),
        *_OTEL_SDK_SETTINGS,
    }
)


def telemetry_env() -> dict[str, str]:
    """This process's telemetry settings, for a server started in another container; empty when telemetry is off.

    Only the settings in ``_FORWARDED_TELEMETRY_ENV`` go, so a credential in this environment, such as the
    collector's ``OTEL_TOKEN`` or exporter headers, stays on the host.
    """
    if not is_telemetry_env_enabled():
        return {}
    return {name: os.environ[name] for name in sorted(_FORWARDED_TELEMETRY_ENV) if name in os.environ}


def is_telemetry_metrics_enabled() -> bool:
    """Return the effective metrics switch after Gym/Lens env precedence."""
    for prefix in (_OTEL_PREFIX, _OTEL_FALLBACK_PREFIX):
        raw = os.environ.get(f"{prefix}_METRICS_ENABLED", "").strip().lower()
        if raw:
            return raw in _TRUTHY
    return True


def memory_profiling_config_from_env(defaults: MemoryProfilingConfig) -> MemoryProfilingConfig:
    """Resolve memory profiling after raw environment variables take precedence."""
    enabled_env = _MEMORY_PROFILING_ENV_FIELD_MAP["enabled"]
    interval_env = _MEMORY_PROFILING_ENV_FIELD_MAP["interval_seconds"]
    return MemoryProfilingConfig.model_validate(
        {
            "enabled": _env_flag(enabled_env, defaults.enabled),
            "interval_seconds": os.environ.get(interval_env, defaults.interval_seconds),
        }
    )


def event_loop_settings_from_env() -> tuple[float, bool]:
    """Return the event-loop sample interval and whether to count tasks, from the environment the supervisor exported."""
    defaults = TelemetryConfig()
    interval = float(
        os.environ.get(
            _EVENT_LOOP_ENV_FIELD_MAP["event_loop_sample_interval_seconds"],
            defaults.event_loop_sample_interval_seconds,
        )
    )
    if interval <= 0:
        interval = defaults.event_loop_sample_interval_seconds
    task_count = _env_flag(_EVENT_LOOP_ENV_FIELD_MAP["event_loop_task_count"], defaults.event_loop_task_count)
    return interval, task_count


def telemetry_config_from_global_config(global_config_dict: Any) -> TelemetryConfig:
    """Build a :class:`TelemetryConfig` from Gym's merged global config dict.

    Reads the optional top-level ``telemetry:`` block. A run that never mentions
    telemetry gets the all-defaults config, which is disabled.
    """
    block: Any = None
    if global_config_dict is not None:
        try:
            block = global_config_dict.get(TELEMETRY_KEY_NAME)
        except (AttributeError, TypeError):
            block = None
    if block is None:
        return TelemetryConfig()

    # OmegaConf nodes are Mapping-like but not dicts; resolve them before validating.
    if isinstance(block, DictConfig):
        block = OmegaConf.to_container(block, resolve=True)
    return TelemetryConfig.model_validate(block)


def configure_telemetry_env(telemetry_config: Union[TelemetryConfig, None]) -> Optional[str]:
    """Translate the ``telemetry:`` block into env vars for spawned server processes.

    Call once in the supervisor, **before** spawning any server. ``os.environ`` is what
    ``Popen`` snapshots into each child, so this is how a YAML setting reaches a server
    process that shares nothing else with its parent.

    Uses ``setdefault`` throughout: a raw ``NEMO_GYM_OTEL_*`` / ``NEMO_LENS_*`` /
    ``OTEL_SERVICE_NAME`` / ``OTEL_EXPORTER_OTLP_*`` set by the user always wins over YAML.

    Returns the run id shared by every process in this run, or ``None`` when telemetry is
    disabled.
    """
    if telemetry_config is None:
        return None

    # Decide enablement before writing anything. A config with no `telemetry:` block
    # resolves to enabled=False, and exporting that would write
    # NEMO_GYM_OTEL_ENABLED=0 — which then shadows a `NEMO_LENS_ENABLED=1` the user set,
    # because the Gym-prefixed variable deliberately wins over the lens fallback. The
    # documented one-liner would silently do nothing.
    if not (telemetry_config.enabled or is_telemetry_env_enabled()):
        return None

    # `enabled` carries the *effective* value, not the config's. Writing the config's
    # False here is what would shadow the env var that just enabled us; writing True with
    # setdefault still lets an explicit NEMO_GYM_OTEL_ENABLED=0 turn everything off.
    enabled_env = _ENV_FIELD_MAP["enabled"]
    os.environ.setdefault(enabled_env, "1")

    for field, env_name in _ENV_FIELD_MAP.items():
        if field == "enabled":
            continue
        value = getattr(telemetry_config, field, None)
        if value is None:
            continue
        fallback = _lens_fallback_name(env_name)
        fallback_value = os.environ.get(fallback, "").strip()
        if field in _LENS_FIELDS and fallback_value:
            if field in telemetry_config.model_fields_set and not _same_setting(value, fallback_value):
                logger.warning(
                    "telemetry.%s=%r from the config is ignored because %s=%r is set",
                    field,
                    value,
                    fallback,
                    fallback_value,
                )
            continue
        os.environ.setdefault(env_name, "1" if value is True else "0" if value is False else str(value))

    for field, env_name in _MEMORY_PROFILING_ENV_FIELD_MAP.items():
        value = getattr(telemetry_config.memory_profiling, field)
        os.environ.setdefault(env_name, "1" if value is True else "0" if value is False else str(value))

    for field, env_name in _EVENT_LOOP_ENV_FIELD_MAP.items():
        value = getattr(telemetry_config, field)
        os.environ.setdefault(env_name, "1" if value is True else "0" if value is False else str(value))

    for field, env_name in _OTLP_ENV_FIELD_MAP.items():
        value = getattr(telemetry_config, field, None)
        if value is not None:
            os.environ.setdefault(env_name, str(value))

    if telemetry_config.service_name:
        os.environ.setdefault(_SERVICE_NAME_ENV, str(telemetry_config.service_name))

    if not is_telemetry_env_enabled():
        return None

    # One run id for the whole fleet, so every server's spans and metrics carry the same
    # nemo.run.id resource attribute and a backend can group them. Generated here because
    # the supervisor is the only process that sees the whole run; each server would
    # otherwise mint its own.
    run_id_env = f"{_OTEL_PREFIX}_RUN_ID"
    run_id = os.environ.get(run_id_env, "").strip() or os.environ.get(f"{_OTEL_FALLBACK_PREFIX}_RUN_ID", "").strip()
    if not run_id:
        run_id = os.environ.get("SLURM_JOB_ID", "").strip() or uuid4().hex[:12]
        os.environ[run_id_env] = run_id
    return run_id


#: Packages a Gym server process needs in order to export telemetry. `nemo-lens[sdk]`
#: brings the providers and exporters; the FastAPI instrumentation package backs
#: `instrument_fastapi`, which nemo-lens imports lazily. Outbound aiohttp calls need no
#: instrumentation package: `server_utils.request` makes its own CLIENT span and injects
#: `traceparent`.
_SERVER_TELEMETRY_PACKAGES = (
    ("nemo-lens", "nemo-lens[sdk]"),
    ("opentelemetry-instrumentation-fastapi", "opentelemetry-instrumentation-fastapi"),
)


def _direct_reference(requirement_name: str, direct_url: dict) -> Optional[str]:
    """PEP 508 direct reference for a PEP 610 ``direct_url.json`` record.

    Covers the three shapes the record can take: a VCS checkout pinned to its commit, a
    local directory, and an archive such as a wheel installed from a file or a URL. Each
    keeps its ``subdirectory``. Returns None when the record has nothing reinstallable,
    so the caller can fall back to a version pin.
    """
    url = direct_url.get("url")
    if not url:
        return None
    vcs_info = direct_url.get("vcs_info")
    if vcs_info:
        commit = vcs_info.get("commit_id") or vcs_info.get("requested_revision")
        if not commit:
            return None
        url = f"{vcs_info.get('vcs', 'git')}+{url}@{commit}"
    elif "dir_info" in direct_url:
        # A local directory install (`pip install /path` or `-e /path`) has a version no
        # index serves; the server venv installs the same directory.
        if not url.startswith("file:"):
            return None
    elif "archive_info" not in direct_url:
        return None
    subdirectory = direct_url.get("subdirectory")
    if subdirectory:
        url = f"{url}#subdirectory={subdirectory}"
    # No spaces around the '@'. PEP 508 allows either form, but `setup_env_command`
    # interpolates this into a shell command line and joins head_server_deps unquoted, so
    # the spaced form would be split into separate arguments. Quoting at that call site
    # would be the better fix and is tracked separately.
    return f"{requirement_name}@{url}"


def installed_requirement(dist_name: str, requirement_name: str) -> Optional[str]:
    """Build a requirement string pinning *dist_name* to the copy installed right here.

    Prefers the recorded install source over the version number. A git-installed
    nemo-lens reports a local version such as ``0.2.0+b85578f`` that exists on no index,
    so ``==`` would be unsatisfiable; the recorded VCS URL and commit reinstall exactly
    what this process is running. The same holds for a wheel built locally and for a
    plugin checked out from a repository subfolder.
    """
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        dist = distribution(dist_name)
    except PackageNotFoundError:
        return None

    try:
        raw = dist.read_text("direct_url.json")
        if raw:
            import json

            requirement = _direct_reference(requirement_name, json.loads(raw))
            if requirement is not None:
                return requirement
    except Exception:  # pragma: no cover - metadata is best-effort
        logger.debug("nemo-lens: could not read direct_url.json for %s", dist_name, exc_info=True)

    return f"{requirement_name}=={dist.version}"


def server_venv_requirements() -> list:
    """Extra requirements to install into every per-server venv.

    Gym builds an isolated venv per server, and those venvs install ``nemo-gym[dev]`` —
    not ``nemo-gym[telemetry]``. Without this, telemetry would be enabled in the
    supervisor and simply absent in every server process, which is the one
    configuration that produces a trace with a hole in the middle of it.

    Pinning is derived from what *this* process has installed rather than restated here.
    A ``[tool.uv.sources]`` entry only governs dependencies resolved through the local
    project: a bare ``nemo-lens[sdk]`` passed to ``uv pip install`` ignores it and
    resolves from PyPI, which would put lens 0.1.0 in the servers while the supervisor
    runs the pinned commit. Reading the installed distribution's ``direct_url.json``
    makes that skew impossible by construction instead of by keeping two pins in sync.

    The locked component installer selects the telemetry extra and checks these
    parent requirements against the resulting environment. A version or source
    mismatch uses compatibility resolution with the inherited parent requirements.
    Failed syncs and stale locks remain fatal.
    Returns an empty list when telemetry is off or nemo-lens is not installed.
    """
    if not is_telemetry_env_enabled():
        return []
    requirements = []
    for dist_name, requirement_name in _SERVER_TELEMETRY_PACKAGES:
        requirement = installed_requirement(dist_name, requirement_name)
        if requirement is not None:
            requirements.append(requirement)
    if not any(req.startswith("nemo-lens") for req in requirements):
        logger.warning(
            "telemetry is enabled but nemo-lens is not installed in this process, so the "
            "server venvs will not get it either. Install it with: uv sync --extra telemetry"
        )
        return []
    return requirements


def _build_resource_attributes(server_name: Optional[str], server_type: Optional[str]) -> dict:
    """Process-lifetime resource attributes.

    Only values constant for this process's whole life belong here — anything that varies
    per request is a span attribute instead
    (``kb/knowledge/conventions/telemetry-classification.md``).
    """
    from nemo_gym.package_info import __version__

    attrs: dict[str, Any] = {"nemo.gym.version": __version__}
    if server_name:
        attrs["nemo.gym.server.name"] = server_name
    if server_type:
        attrs["nemo.gym.server.type"] = server_type
    # The Uvicorn workers of one server share its name and type, so the process ID is what tells their metrics apart.
    attrs["process.pid"] = os.getpid()
    return attrs


def _service_instance_id(run_id: str, server_name: Optional[str]) -> str:
    """A globally unique name for this process, behind a readable prefix.

    The server name makes it legible and the PID separates one server's Uvicorn workers,
    but neither is unique on its own: a PID repeats across hosts and across container PID
    namespaces. The random suffix is what actually satisfies the semantic convention.
    Absent parts are omitted rather than left as empty segments.

    The run id is included only when this process was configured with one. A standalone
    server gets ``<name>-<pid>-<nonce>``; nemo-lens still mints a ``nemo.run.id`` for it
    afterwards, inside ``setup_telemetry``, which is too late to appear here.

    Called once per process: ``init_telemetry`` sets ``_INITIALISED`` under ``_INIT_LOCK``
    and returns early afterwards, so the suffix is stable for the process's lifetime.
    """
    # Eight hex digits, like the truncated run id above: this only has to separate the
    # processes of one run, not be unique across every run ever submitted.
    nonce = uuid4().hex[:8]
    return "-".join(part for part in (run_id, server_name, str(os.getpid()), nonce) if part)


def _sdk_meter_provider_installed() -> bool:
    """Whether a real OpenTelemetry SDK meter provider, not a no-op or proxy, is registered."""
    try:
        from opentelemetry import metrics
        from opentelemetry.sdk.metrics import MeterProvider
    except ImportError:
        return False
    return isinstance(metrics.get_meter_provider(), MeterProvider)


def _sdk_tracer_provider_installed() -> bool:
    """Whether a real OpenTelemetry SDK tracer provider, not a no-op or proxy, is registered."""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
    except ImportError:
        return False
    return isinstance(trace.get_tracer_provider(), TracerProvider)


def rollout_span_attributes() -> dict[str, str]:
    """The correlation attribute Gym's endpoint spans carry, for spans opened by code that does not
    know about rollouts (the sandbox API). Empty outside a rollout context."""
    from nemo_gym.core.episode_context import current_rollout_id

    rollout_id = current_rollout_id()
    return {"nemo.gym.rollout.id": rollout_id} if rollout_id else {}


def _register_sandbox_span_attributes() -> None:
    """Hand the sandbox API its extra span attributes. The sandbox package must not import rollout
    correlation itself: `global_config` imports the sandbox registry while initialising."""
    from nemo_gym.sandbox.observability import set_span_attribute_provider

    set_span_attribute_provider(rollout_span_attributes)


def init_telemetry(
    server_name: Optional[str] = None,
    server_type: Optional[str] = None,
    resource_attributes: Optional[dict] = None,
) -> Optional["TelemetryHandle"]:
    """Initialise this process's telemetry. Call once per process; idempotent.

    Reads the ``NEMO_GYM_OTEL_*`` environment that :func:`configure_telemetry_env` put in
    place, so a server process needs no config file access to agree with its siblings.

    Args:
        server_name: This server's Gym config name (e.g. ``example_single_tool_call``).
            Used to disambiguate ``service.name`` across the fleet.
        server_type: ``resources_servers`` | ``responses_api_agents`` |
            ``responses_api_models``, or ``supervisor`` for the CLI.
        resource_attributes: Extra process-lifetime attributes to merge.

    Returns:
        The :class:`TelemetryHandle`, or ``None`` when nemo-lens is absent or telemetry is
        disabled. When another library already initialised nemo-lens in this process, a
        handle over its providers; Gym's service name and resource attributes do not apply
        then. Never raises: a telemetry failure must not take a server down.
    """
    global _TELEMETRY_HANDLE, _METRICS_EXPORTING, _TRACES_EXPORTING, _INITIALISED, _OWNS_PROVIDERS
    # The whole check-and-set plus the actual setup_telemetry() call is one critical
    # section: without the lock, two threads can both observe `_INITIALISED is False`
    # before either sets it and both call setup_telemetry, which nemo-lens raises on for
    # a second call in the same process (or, depending on version, silently registers
    # duplicate OTel providers).
    with _INIT_LOCK:
        if _INITIALISED:
            return _TELEMETRY_HANDLE
        _INITIALISED = True

        # Checked before importing lens so a disabled process never pays the import.
        if not is_telemetry_env_enabled():
            return None

        try:
            from nemo.lens import NemoLensConfig, TelemetryHandle, get_meter, get_tracer, setup_telemetry
            from nemo.lens import handle as lens_handle
            from nemo.lens.semconv import NV_DL_RANK, NV_DL_WORLD_SIZE
        except ImportError:
            logger.debug("nemo-lens is not installed; telemetry stays disabled")
            return None

        # Registers Gym's span groups, which setup_telemetry resolves the spec against.
        import nemo_gym.telemetry.span_groups  # noqa: F401

        _register_sandbox_span_attributes()

        # nemo-lens raises on a second setup_telemetry in one process. Its init flag is
        # private, but it is the only signal that another library owns the providers. Lens
        # sets it only for an enabled setup, so the owner is exporting.
        if getattr(lens_handle, "_INITIALIZED", False):
            _TELEMETRY_HANDLE = TelemetryHandle(tracer=get_tracer(), meter=get_meter(), is_exporting=True)
            # Lens registers an SDK meter provider only when the owner enabled metrics.
            _METRICS_EXPORTING = _sdk_meter_provider_installed()
            _TRACES_EXPORTING = _sdk_tracer_provider_installed()
            logger.info(
                "nemo-lens was already initialised in this process; Gym reuses its providers "
                "and span-group spec (server=%s)",
                server_name,
            )
            return _TELEMETRY_HANDLE

        try:
            config = NemoLensConfig.from_env(prefix=_OTEL_PREFIX, fallback_prefix=_OTEL_FALLBACK_PREFIX)
        except ValueError:
            logger.warning("nemo-lens: invalid telemetry environment; telemetry disabled", exc_info=True)
            return None

        if not config.enabled:
            return None

        # service.name per server, so a backend's service map shows three named Gym
        # services rather than three copies of one. The unsuffixed name is kept as a
        # resource attribute so the fleet is still groupable.
        service_group = config.service_name
        if server_name and _env_flag(_ENV_FIELD_MAP["service_name_per_server"], True):
            config.service_name = f"{service_group}/{server_name}"

        attrs = _build_resource_attributes(server_name, server_type)
        attrs["nemo.gym.service_group"] = service_group
        # Each Gym server is its own single-process world. nemo-lens warns when a process
        # reports no rank, since the collector could not filter it by rank.
        attrs[NV_DL_RANK] = 0
        attrs[NV_DL_WORLD_SIZE] = 1
        # Named here because nemo-lens derives it as f"{run_id}-rank{rank}" otherwise.
        # With the rank above pinned to 0 and run_id shared fleet-wide by design, that
        # derivation hands every server in the job the same instance id.
        #
        # nemo-lens ranks caller attributes above environment ones, so this replaces a
        # ``service.instance.id`` set in ``OTEL_RESOURCE_ATTRIBUTES``. That is what a
        # fleet needs: Gym's servers are spawned into one shared environment, so a single
        # inherited value would name every one of them identically. A caller that wants
        # its own id passes ``resource_attributes`` below, which still wins.
        attrs["service.instance.id"] = _service_instance_id(config.run_id, server_name)
        if resource_attributes:
            attrs.update(resource_attributes)

        global _LOG_PROVIDER
        try:
            if config.logs_enabled:
                from opentelemetry._logs import get_logger_provider

                previous_logs = get_logger_provider()
            handle = setup_telemetry(config, resource_attributes=attrs)
            if config.logs_enabled and (provider := get_logger_provider()) is not previous_logs:
                _LOG_PROVIDER = provider
        except Exception:
            logger.warning("nemo-lens: telemetry setup failed; continuing without it", exc_info=True)
            return None

        _TELEMETRY_HANDLE = handle
        _OWNS_PROVIDERS = True
        _METRICS_EXPORTING = bool(config.metrics_enabled and handle.is_exporting)
        _TRACES_EXPORTING = bool(config.traces_enabled and handle.is_exporting)

        if config.logs_enabled and handle.is_exporting:
            try:
                from nemo.lens.logging_bridge import setup_logging_bridge

                setup_logging_bridge()
            except Exception:
                logger.warning("nemo-lens: failed to set up the logging bridge", exc_info=True)

        logger.info(
            "nemo-lens telemetry initialised (service=%s, exporting=%s, run_id=%s, groups=%s)",
            config.service_name,
            handle.is_exporting,
            config.run_id,
            config.span_groups,
        )
        return handle


def get_telemetry() -> Optional["TelemetryHandle"]:
    """Return this process's telemetry handle, or ``None`` if uninitialised/disabled."""
    return _TELEMETRY_HANDLE


def is_metrics_exporter_active() -> bool:
    """Whether this process has an active metrics exporter for Gym to record into.

    True after Gym's own telemetry setup succeeds with metrics enabled, or after Gym reuses
    providers that another library set up with metrics enabled. Unlike
    :func:`is_telemetry_metrics_enabled`, this stays false until telemetry is set up.
    """
    return _METRICS_EXPORTING


def is_span_group_or_metrics_active(group: str) -> bool:
    """Whether a site that both spans ``group`` and records metrics should take its instrumented path.

    Spans follow ``span_groups`` and metrics follow the metrics exporter, independently, so a
    site instruments when either is on. ``managed_span`` still checks the span group itself.
    """
    if _METRICS_EXPORTING:
        return True
    # Function-local, like every lens import in this module.
    from nemo_gym.telemetry._fallbacks import is_span_group_enabled

    return is_span_group_enabled(group)


def is_trace_exporter_active() -> bool:
    """Whether this process exports spans.

    With traces off, nemo-lens still enables the configured span groups, so a span site runs against a tracer that records nothing.
    Sites whose only output is spans, or trace context for spans downstream, check this as well to skip that work.
    """
    return _TRACES_EXPORTING


def shutdown_telemetry(timeout_ms: int = 5000) -> None:
    """Flush and shut down this process's telemetry providers.

    Idempotent — ``TelemetryHandle.shutdown`` guards against a second call, and Gym
    reaches this from more than one terminal path. A no-op when Gym reused providers that
    another library set up. Never raises.
    """
    handle = _TELEMETRY_HANDLE
    if handle is None or not _OWNS_PROVIDERS:
        return
    global _SHUTDOWN
    deadline = time.monotonic() + timeout_ms / 1000
    logs = _LOG_PROVIDER

    def finish() -> None:
        # Lens shuts down tracing and metrics. The SDK otherwise flushes its logs separately at interpreter exit.
        if logs is not None:
            try:
                from inspect import signature

                if "timeout_millis" in signature(logs.shutdown).parameters:
                    logs.shutdown(timeout_millis=timeout_ms)
                else:
                    logs.shutdown()
            except Exception:
                logger.warning("Error during log provider shutdown", exc_info=True)
        try:
            handle.shutdown(timeout_ms=max(1, int((deadline - time.monotonic()) * 1000)))
        except Exception:
            logger.warning("nemo-lens: error during telemetry shutdown", exc_info=True)

    with _INIT_LOCK:
        if _SHUTDOWN is None or _SHUTDOWN[0] is not handle:
            thread = threading.Thread(target=finish, daemon=True, name="gym-telemetry-shutdown")
            try:
                thread.start()
            except RuntimeError:
                # The interpreter can already be finalizing during an atexit call.
                return
            _SHUTDOWN = handle, thread
        thread = _SHUTDOWN[1]
    if thread is not threading.current_thread():
        thread.join(max(0, deadline - time.monotonic()))


def _reset_for_testing() -> None:
    """Drop the process-global handle so a test can initialise again.

    Test-only. Production code has exactly one init per process, which is what
    ``_INITIALISED`` enforces.
    """
    global _TELEMETRY_HANDLE, _METRICS_EXPORTING, _TRACES_EXPORTING, _INITIALISED, _OWNS_PROVIDERS
    global _LOG_PROVIDER, _SHUTDOWN
    _LOG_PROVIDER = None
    _SHUTDOWN = None
    _TELEMETRY_HANDLE = None
    _METRICS_EXPORTING = False
    _TRACES_EXPORTING = False
    _INITIALISED = False
    _OWNS_PROVIDERS = False
