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
"""Anonymous usage telemetry sent to NVIDIA.

This is product usage reporting, separate from ``nemo_gym.telemetry`` (OpenTelemetry tracing that goes to the
user's own collector). Events use the shared NeMo telemetry envelope and client ID, with ``nemoSource`` set to
``gym``, and are posted to the NVIDIA telemetry endpoint the other NeMo products use. Each event's fields must
match the ``gym_*`` event definitions registered in the central NeMo telemetry schema; the endpoint rejects
anything else. Two events are sent: ``gym_cli_command`` once per ``gym`` command, and ``gym_run`` once per process
that ran Gym servers or collected rollouts (see ``begin_run``).

Nothing here may slow down or fail a Gym command: events are handed to a detached child process that posts
them, and every error is swallowed and logged at debug level. Every event handed to that process is also appended to
a local log next to the install ID (``sent_events_log_path()``), so anyone can see exactly what Gym sent.

Environment variables:

- ``DO_NOT_TRACK``: any truthy value turns telemetry off.
- ``NEMO_TELEMETRY_ENABLED``: ``true``/``false`` turns telemetry on or off; unset uses the default below.
- ``NEMO_TELEMETRY_ENDPOINT``: overrides the endpoint (HTTPS, or HTTP on localhost for testing).
- ``NEMO_DEPLOYMENT_TYPE``: a registered deployment type, such as ``nvidia-internal`` for NVIDIA's own runs.
- ``NEMO_GYM_TRAINING_LIB``: the training library an integration runs Gym for, set by one that starts
  ``gym env start`` and calls it over HTTP (``unsloth`` or ``miles``). Only registered values are reported, and a
  training library detected in Gym's own process (``nemo_rl``, ``verl``) takes precedence.
"""

import atexit
import json
import logging
import os
import platform
import re
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from urllib.parse import urlparse


logger = logging.getLogger(__name__)

# Off until Gym's events are released in the central NeMo telemetry schema and privacy review approves turning
# it on. Until then only users who set NEMO_TELEMETRY_ENABLED=true send events.
ENABLED_BY_DEFAULT = False

DEFAULT_ENDPOINT = "https://events.telemetry.data.nvidia.com/v1.1/events/json"
# The shared NeMo anonymous telemetry client; products are told apart by nemoSource.
CLIENT_ID = "184482118588404"
NEMO_SOURCE = "gym"
# The central schema version that adds Gym's events.
SCHEMA_VERSION = "1.15"
CLI_COMMAND_EVENT_NAME = "gym_cli_command"

_EVENT_PROTOCOL = "1.6"
_EVENT_SYS_VER = "nemo-telemetry/1.0"
_SEND_TIMEOUT_SECONDS = 5.0
# How long one install ID lasts before it is replaced, the same window other NeMo products use for an ID that outlives
# one run.
INSTALL_ID_ROTATION_SECONDS = 30 * 24 * 60 * 60
# The local log of sent events is replaced by a fresh file once it passes this size; the previous one is kept as .1.
SENT_EVENTS_LOG_MAX_BYTES = 10 * 1024 * 1024
_TRUTHY = ("1", "true", "yes", "on")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Exit codes a shell uses for Ctrl-C (SIGINT) and SIGTERM. Commands that catch the signal themselves exit with these.
_INTERRUPTED_EXIT_CODES = (130, 143)
# Set once this process runs a `gym` command, with that command's gym_run entry point (see `begin_run`).
_in_cli_command = False
_cli_run_entry_point: str | None = None
_CI_ENV_VARS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD")
# Exception types from these packages are Gym's or its dependencies'. Any other exception class could be named by
# the user's own code, so it is reported only as "other". Ray is left out because it builds exception classes at
# runtime that carry the user's own class name.
_REPORTABLE_EXCEPTION_MODULE_PREFIXES = (
    "builtins",
    "nemo_gym",
    "pydantic",
    "hydra",
    "omegaconf",
    "aiohttp",
    "asyncio",
    "yaml",
    "json",
    "subprocess",
    "concurrent",
)


def _is_truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY


def telemetry_enabled() -> bool:
    """Whether usage telemetry is on for this process.

    ``DO_NOT_TRACK`` always wins; otherwise ``NEMO_TELEMETRY_ENABLED`` decides, and when it is unset the
    default applies.
    """
    if _is_truthy(os.environ.get("DO_NOT_TRACK")):
        return False
    setting = os.environ.get("NEMO_TELEMETRY_ENABLED")
    if setting is None:
        return ENABLED_BY_DEFAULT
    return _is_truthy(setting)


def telemetry_endpoint() -> str | None:
    """The endpoint events go to, or None when an override is not HTTPS (or HTTP on localhost)."""
    endpoint = os.environ.get("NEMO_TELEMETRY_ENDPOINT", DEFAULT_ENDPOINT)
    parsed = urlparse(endpoint)
    if parsed.scheme == "https" and parsed.hostname:
        return endpoint
    if parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1"):
        return endpoint
    logger.debug("Ignoring NEMO_TELEMETRY_ENDPOINT: it must be HTTPS, or HTTP on localhost")
    return None


def install_id_path() -> Path:
    """Where the install ID is kept: ``$XDG_CONFIG_HOME/nemo_gym/telemetry_id``, default ``~/.config``."""
    config_home = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(config_home) / "nemo_gym" / "telemetry_id"


def sent_events_log_path() -> Path:
    """The local log of every event handed to the sender: one JSON payload per line, next to the install ID."""
    return install_id_path().with_name("telemetry_sent_events.jsonl")


def _log_sent_event(payload: dict[str, object]) -> None:
    """Append the payload to the local log, starting a new file once it passes the size cap.

    The file is kept private to the user (0600), like the install ID it contains. Each payload is one append of a
    short line, so parallel gym processes don't interleave lines on a local disk. The rollover takes no lock: two
    processes rolling over at once can lose the older history, which is acceptable for a local, best-effort log and
    better than a lock that could stall a gym command.
    """
    path = sent_events_log_path()
    line = json.dumps(payload, separators=(",", ":")) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Rolled over before opening, so the rename never targets an open file (Windows refuses that).
            if path.stat().st_size >= SENT_EVENTS_LOG_MAX_BYTES:
                os.replace(path, path.with_name(f"{path.name}.1"))
        except FileNotFoundError:
            pass  # No log yet, or another process just rolled it over.
        # Binary mode on Windows, so the line keeps its single newline.
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
        try:
            if hasattr(os, "fchmod"):
                with suppress(OSError):  # Some mounts refuse chmod; the line is still written.
                    os.fchmod(fd, 0o600)  # Also narrows a file an older version created with wider permissions.
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        logger.debug("Unable to write the usage telemetry log", exc_info=True)


def _read_install_id(path: Path) -> str | None:
    """The saved install ID, or None when the file is missing, holds anything but a UUID, or is due for rotation."""
    try:
        if time.time() - path.stat().st_mtime >= INSTALL_ID_ROTATION_SECONDS:
            return None
        return str(uuid.UUID(path.read_text().strip()))
    except (OSError, ValueError):
        return None


def _write_private(path: Path, text: str) -> None:
    """Write `text` to a new or truncated file that only the user can read (0600)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if hasattr(os, "fchmod"):
            with suppress(OSError):  # Some mounts refuse chmod; the file is still written.
                os.fchmod(fd, 0o600)
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)


def _create_exclusively(path: Path, install_id: str) -> bool:
    """Save the ID only if no file exists yet; True when this call created it."""
    temp_path = path.with_name(f"{path.name}.{install_id}.tmp")
    try:
        _write_private(temp_path, f"{install_id}\n")
        try:
            # A hard link publishes the complete file atomically and fails if one exists, so concurrent first runs
            # agree on one ID and no reader sees a half-written file.
            os.link(temp_path, path)
            return True
        except FileExistsError:
            return False
        except OSError:
            # Some filesystems (FAT, many SMB and FUSE mounts) have no hard links: fall back to an exclusive create.
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                return False
            with os.fdopen(fd, "w") as file:
                file.write(f"{install_id}\n")
            return True
    finally:
        with suppress(OSError):
            temp_path.unlink(missing_ok=True)


def get_or_create_install_id() -> tuple[str, bool]:
    """Return ``(install_id, created)``, creating and saving a random ID on first use.

    ``created`` is True only when this call created the file, which marks the install's first command. The ID is a
    random UUID replaced with a new one every 30 days, so no ID follows an install for longer;
    a rotation is not a first run. Deleting the file makes a new ID. A file that holds anything but a UUID is
    replaced. If the file can't be written, a fresh ID is returned with ``created`` False, so an unwritable home can't
    make every command look like a first run.
    """
    path = install_id_path()
    existing = _read_install_id(path)
    if existing:
        return existing, False

    install_id = str(uuid.uuid4())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if _create_exclusively(path, install_id):
            return install_id, True
        stored = _read_install_id(path)
        if stored:
            return stored, False
        # An expired, empty or corrupt file is replaced, then read back, so concurrent replacements report the ID
        # that was kept.
        temp_path = path.with_name(f"{path.name}.{install_id}.tmp")
        _write_private(temp_path, f"{install_id}\n")
        os.replace(temp_path, path)
        return _read_install_id(path) or install_id, False
    except OSError:
        logger.debug("Unable to save the usage telemetry install ID", exc_info=True)
        return install_id, False


_DEPLOYMENT_TYPES = ("library", "api", "cli", "sdk", "nmp", "slurm", "slurm-nvidia-internal", "nvidia-internal")


def deployment_type(*, default: str) -> str:
    """``NEMO_DEPLOYMENT_TYPE`` when it names a registered value, else ``default``.

    NVIDIA's own runs set ``nvidia-internal`` or ``slurm-nvidia-internal``, the variable the other NeMo products read,
    so their usage can be told apart from users'.
    """
    setting = os.environ.get("NEMO_DEPLOYMENT_TYPE", "").strip().lower()
    return setting if setting in _DEPLOYMENT_TYPES else default


def _os_family() -> str:
    system = platform.system().lower()
    return system if system in ("linux", "darwin", "windows") else "other"


def _is_ci() -> bool:
    return any(os.environ.get(name) for name in _CI_ENV_VARS)


def _gym_version() -> str:
    try:
        from nemo_gym.package_info import __version__

        return __version__
    except Exception:
        return "undefined"


def install_source() -> str:
    """``source`` for an editable or local-directory install, ``git`` for a git URL, else ``pypi``."""
    try:
        from importlib.metadata import PackageNotFoundError, distribution

        try:
            direct_url = distribution("nemo-gym").read_text("direct_url.json")
        except PackageNotFoundError:
            return "source"
        if not direct_url:
            return "pypi"
        info = json.loads(direct_url)
        if "vcs_info" in info:
            return "git"
        if "dir_info" in info:
            return "source"
        return "pypi"
    except Exception:
        return "undefined"


def reportable_exception_type(exc: BaseException | None) -> str:
    """The exception class name when Gym or a dependency defines it, ``other`` for user-defined classes."""
    if exc is None:
        return "none"
    exc_type = type(exc)
    module = exc_type.__module__ or ""
    if module.split(".")[0] in _REPORTABLE_EXCEPTION_MODULE_PREFIXES and _IDENTIFIER.fullmatch(exc_type.__name__):
        return exc_type.__name__
    return "other"


def _iso_timestamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def build_payload(*, event_name: str, parameters: dict[str, object], session_id: str) -> dict[str, object]:
    """Wrap one event in the NeMo telemetry envelope. Fields marked "undefined" are fixed by the envelope."""
    now = _iso_timestamp(datetime.now(timezone.utc))
    return {
        "browserType": "undefined",
        "clientId": CLIENT_ID,
        "clientType": "Native",
        "clientVariant": "Release",
        "clientVer": _gym_version(),
        "cpuArchitecture": platform.machine(),
        "deviceGdprBehOptIn": "None",
        "deviceGdprFuncOptIn": "None",
        "deviceGdprTechOptIn": "None",
        "deviceId": "undefined",
        "deviceMake": "undefined",
        "deviceModel": "undefined",
        "deviceOS": "undefined",
        "deviceOSVersion": "undefined",
        "deviceType": "undefined",
        "eventProtocol": _EVENT_PROTOCOL,
        "eventSchemaVer": SCHEMA_VERSION,
        "eventSysVer": _EVENT_SYS_VER,
        "externalUserId": "undefined",
        "gdprBehOptIn": "None",
        "gdprFuncOptIn": "None",
        "gdprTechOptIn": "None",
        "idpId": "undefined",
        "integrationId": "undefined",
        "productName": "undefined",
        "productVersion": "undefined",
        "sentTs": now,
        "sessionId": session_id,
        "userId": "undefined",
        "events": [{"ts": now, "name": event_name, "parameters": parameters}],
    }


def build_cli_command_parameters(
    *,
    command: str,
    exit_code: int,
    exc: BaseException | None,
    duration_sec: float,
    first_run: bool,
) -> dict[str, object]:
    """The ``gym_cli_command`` event fields. Every field is required by the registered schema."""
    return {
        "nemoSource": NEMO_SOURCE,
        "deploymentType": deployment_type(default="cli"),
        "taskStatus": _cli_task_status(exit_code, exc),
        "command": command,
        "exitCode": exit_code,
        "exceptionType": reportable_exception_type(exc),
        "durationSec": round(duration_sec, 3),
        "firstRun": first_run,
        "isCi": _is_ci(),
        "installSource": install_source(),
        "pythonVersion": f"{sys.version_info.major}.{sys.version_info.minor}",
        "os": _os_family(),
    }


# The detached child runs this with `python -I -c`: standard library only, so it starts in milliseconds and never
# imports Gym, the user's working directory, or anything else on their path. A single blocking POST in its own
# process is outside what the AGENTS.md aiohttp rule guards against (pooled async clients under high concurrency).
_SENDER_SOURCE = """
import sys, urllib.request
body = sys.stdin.buffer.read()
request = urllib.request.Request(sys.argv[1], data=body, headers={"Content-Type": "application/json"})
try:
    urllib.request.urlopen(request, timeout=float(sys.argv[2])).close()
except Exception:
    pass
"""


def _spawn_sender(payload: dict[str, object]) -> subprocess.Popen | None:
    """Hand the payload to a detached child process, so the command never waits on the network."""
    endpoint = telemetry_endpoint()
    if endpoint is None:
        return None
    detach: dict[str, object] = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
        if sys.platform == "win32"
        else {"start_new_session": True}
    )
    # The payload goes over stdin so it never shows in process listings. The child gets no stdout or stderr, so a
    # shell command substitution doesn't wait for it.
    process = subprocess.Popen(
        [sys.executable, "-I", "-c", _SENDER_SOURCE, endpoint, str(_SEND_TIMEOUT_SECONDS)],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **detach,
    )
    assert process.stdin is not None
    process.stdin.write(json.dumps(payload).encode())
    process.stdin.close()
    return process


def send_event(payload: dict[str, object]) -> None:
    """Hand one payload to the detached sender and record it in the local log of sent events.

    Does nothing when telemetry is off, so every caller honors the opt-out.
    """
    if not telemetry_enabled():
        return
    if _spawn_sender(payload) is not None:
        _log_sent_event(payload)


def record_cli_command(*, command: str, exit_code: int, exc: BaseException | None, duration_sec: float) -> None:
    """Send one ``gym_cli_command`` event when telemetry is on. Never raises."""
    try:
        if not telemetry_enabled() or telemetry_endpoint() is None:
            return
        install_id, first_run = get_or_create_install_id()
        parameters = build_cli_command_parameters(
            command=command, exit_code=exit_code, exc=exc, duration_sec=duration_sec, first_run=first_run
        )
        send_event(build_payload(event_name=CLI_COMMAND_EVENT_NAME, parameters=parameters, session_id=install_id))
    except Exception:
        logger.debug("Unable to record usage telemetry", exc_info=True)


def _cli_task_status(exit_code: int, exc: BaseException | None) -> str:
    if isinstance(exc, KeyboardInterrupt) or exit_code in _INTERRUPTED_EXIT_CODES:
        return "interrupted"
    if exit_code == 0 and exc is None:
        return "success"
    return "failure"


def _exit_code(exc: SystemExit) -> int:
    if exc.code is None:
        return 0
    if isinstance(exc.code, int):
        return exc.code
    # sys.exit("message") prints the message and exits with status 1.
    return 1


@contextmanager
def cli_command_telemetry(command: str, *, run_entry_point: str | None = None) -> Iterator[None]:
    """Time the wrapped CLI command and record its outcome, re-raising anything it raises.

    ``run_entry_point`` names the ``gym_run`` entry point of a command that runs Gym servers or collects rollouts.
    Its run is recorded here with the command's outcome, so both events agree on it.
    """
    global _in_cli_command, _cli_run_entry_point
    _in_cli_command, _cli_run_entry_point = True, run_entry_point
    started = time.monotonic()
    exit_code, error = 0, None
    try:
        yield
    except SystemExit as exc:
        exit_code = _exit_code(exc)
        raise
    except BaseException as exc:
        exit_code, error = (130 if isinstance(exc, KeyboardInterrupt) else 1), exc
        raise
    finally:
        # The command first: it reports whether this is the installation's first command, which the run's own
        # install ID lookup would otherwise claim.
        record_cli_command(command=command, exit_code=exit_code, exc=error, duration_sec=time.monotonic() - started)
        _record_run(_cli_task_status(exit_code, error))


# ---------------------------------------------------------------------------------------------------------------------
# gym_run: one event per process that ran Gym servers or collected rollouts.
#
# A run begins when `ServerSupervisor.start()` runs, or a `--no-serve` collection starts. Inside `gym env start` or
# `gym eval run` the CLI names the entry point and records the run when the command ends, with the command's outcome.
# Anywhere else, such as a trainer that serves Gym in its own process, it is a `library` run, recorded by the
# supervisor's `shutdown()` or, for a caller that never shuts it down, at interpreter exit. Another CLI command that
# starts servers (`gym eval reverify`, `gym dataset validate`) records no run: its `gym_cli_command` event covers it.
# Rollout collection in the same process adds its counts. Server processes never begin a run.

RUN_EVENT_NAME = "gym_run"
ENTRY_POINTS = ("env_start", "eval_run", "eval_run_no_serve", "library")
# Training libraries detected when they run Gym in their own process; each imports a package of this name.
_DETECTED_TRAINING_LIBRARIES = ("nemo_rl", "verl")
# Every training library the registered schema accepts, so also what NEMO_GYM_TRAINING_LIB may declare.
_TRAINING_LIBRARIES = ("nemo_rl", "verl", "unsloth", "miles")
TRAINING_LIB_ENV_VAR = "NEMO_GYM_TRAINING_LIB"
# Component names are reported only when Gym ships a component of that name; any other name is "custom".
_CUSTOM = "custom"
# The shape the registered schema accepts for a component name; a shipped name of any other shape is also "custom".
_COMPONENT_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_RESOURCES_SERVERS_DIR = "resources_servers"
_AGENTS_DIR = "responses_api_agents"
_MODELS_DIR = "responses_api_models"
_ENVIRONMENT_SERVERS_DIR = "environment_servers"
# Where the benchmarks Gym ships live: JSONL benchmarks, and committed task-folder entries.
_BENCHMARKS_DIR = "benchmarks"
_TASK_FOLDER_ENTRIES_DIR = "environments/harbor"
# Where a run's tasks came from (the registered taskSources values): a benchmark Gym ships, Harbor's public registry
# or its package store, a git repository, task folders on disk, or rows from any other dataset.
TASK_SOURCES = ("gym_benchmark", "harbor_registry", "harbor_package", "git", "task_folder", "jsonl")
# `manifest.toml`'s `[dataset].source` for each fetched task-folder dataset, as a task source.
_TASK_FOLDER_SOURCES = {
    "harbor-registry": "harbor_registry",
    "harbor-package-store": "harbor_package",
    "git": "git",
    "local": "task_folder",
}
# The shape the registered schema accepts for a dataset name: a benchmark name, or a Harbor registry dataset with its
# version.
_DATASET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}(@[A-Za-z0-9][A-Za-z0-9._-]{0,63})?")
_HARBOR_REF_PREFIX = "harbor:"
# Each list field carries at most this many distinct values, the registered schema's maxItems.
_MAX_LIST_VALUES = 32
# A model name is reported as configured when it has this shape (a Hugging Face style ID), "local_path" when it is a
# file path, and "other" otherwise. The same rule as Safe Synthesizer's model fields.
_MODEL_NAME = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]{0,63}/)?[A-Za-z0-9][A-Za-z0-9._-]{0,126}")
_WINDOWS_PATH = re.compile(r"[A-Za-z]:[\\/]")
# The key a model server instance's config names its model with: `model`, or `<provider>_model` such as
# `openai_model`.
_MODEL_NAME_KEY = re.compile(r"(.+_)?model")
# Every server process Gym starts has this set; a run is never begun there.
_SERVER_PROCESS_ENV_VAR = "NEMO_GYM_CONFIG_PATH"


@dataclass
class _Run:
    entry_point: str
    pid: int
    started: float
    resources_servers: set[str] = field(default_factory=set)
    environment_servers: set[str] = field(default_factory=set)
    agent_harnesses: set[str] = field(default_factory=set)
    model_server_types: set[str] = field(default_factory=set)
    model_names: set[str] = field(default_factory=set)
    task_sources: set[str] = field(default_factory=set)
    dataset_names: set[str] = field(default_factory=set)
    # The tasksets this process prepared from task folders. The run config declares each as a `type: benchmark`
    # dataset of the same name, which is no Gym benchmark even when the name matches one.
    prepared_tasksets: set[str] = field(default_factory=set)
    task_count: int = 0
    rollout_count: int = 0
    concurrency: int = 0
    recorded: bool = False


_run: _Run | None = None
_run_lock = threading.Lock()
# Task sources noted before this process's run began, such as a `gym eval run <target>` that prepares its task
# folders before it starts the servers. Keyed by process, so a forked child does not inherit its parent's.
_pending_task_sources: dict[int, set[tuple[str, str]]] = {}
_pending_tasksets: dict[int, set[str]] = {}


def _current_run() -> _Run | None:
    run = _run
    if run is None or run.recorded or run.pid != os.getpid():
        return None
    return run


def record_no_run() -> None:
    """Make the current CLI command record no ``gym_run``, for a command path that is not one, such as an oracle
    validation started from ``gym eval run``. Call it before any servers start."""
    global _cli_run_entry_point
    _cli_run_entry_point = None


def begin_run() -> None:
    """Start this process's run record, unless one is already open. Never raises.

    Inside a CLI command the run takes that command's entry point, and a command without one records no run. Outside
    the CLI it is a ``library`` run.
    """
    global _run
    try:
        if not telemetry_enabled() or os.environ.get(_SERVER_PROCESS_ENV_VAR):
            return
        entry_point = _cli_run_entry_point if _in_cli_command else "library"
        if entry_point is None:
            return
        if entry_point not in ENTRY_POINTS:
            raise ValueError(f"Unknown gym_run entry point: {entry_point!r}")
        with _run_lock:
            if _run is not None and _run.pid == os.getpid():
                return
            _run = _Run(entry_point=entry_point, pid=os.getpid(), started=time.monotonic())
            for source, dataset_name in _pending_task_sources.pop(os.getpid(), set()):
                _run.task_sources.add(source)
                _run.dataset_names.add(dataset_name)
            _run.prepared_tasksets |= _pending_tasksets.pop(os.getpid(), set())
        if entry_point == "library":
            # A library caller may never call shutdown(), so its run is recorded at interpreter exit at the latest.
            atexit.register(_record_run_at_exit)
    except Exception:
        logger.debug("Unable to begin the usage telemetry run record", exc_info=True)


@cache
def _shipped_names(subdir: str) -> frozenset[str]:
    """The directories Gym ships directly under ``subdir`` (a ``/``-separated path from the install root): the
    installed package's files, or a checkout's tracked ones.

    A directory merely present under the install root does not count: in a source checkout that may be the user's own
    untracked component.
    """
    from nemo_gym import PARENT_DIR

    try:
        if (PARENT_DIR / "pyproject.toml").exists():
            listed = subprocess.run(
                ["git", "-C", str(PARENT_DIR), "ls-files", "-z", "--", subdir],
                capture_output=True,
                timeout=10,
                check=True,
            ).stdout.decode(errors="replace")
            paths = [Path(path).parts for path in listed.split("\0") if path]
        else:
            from importlib.metadata import files

            paths = [file.parts for file in files("nemo-gym") or ()]
    except Exception:
        logger.debug("Unable to list the components Gym ships", exc_info=True)
        return frozenset()
    prefix = tuple(subdir.split("/"))
    depth = len(prefix)
    return frozenset(parts[depth] for parts in paths if len(parts) > depth + 1 and tuple(parts[:depth]) == prefix)


def bucket_component_name(subdir: str, name: str) -> str:
    """``name`` when Gym ships a component of that name under ``subdir``, else ``custom``."""
    return name if name in _shipped_names(subdir) and _COMPONENT_NAME.fullmatch(name) else _CUSTOM


def sanitize_model_name(name: str) -> str:
    """The configured model name, ``local_path`` for a file path, ``other`` for anything not shaped like a model ID."""
    name = name.strip()
    if (
        name.startswith(("/", "~", ".", "\\", "file:"))
        or _WINDOWS_PATH.match(name)
        or os.path.exists(os.path.expanduser(name))
    ):
        return "local_path"
    return name if _MODEL_NAME.fullmatch(name) else "other"


def _model_name(instance_config: object) -> str | None:
    if not isinstance(instance_config, Mapping):
        return None
    for key in instance_config:
        if not isinstance(key, str) or not _MODEL_NAME_KEY.fullmatch(key):
            continue
        try:
            value = instance_config[key]
        except Exception:
            # An unresolvable interpolation or a missing value names no model.
            continue
        if isinstance(value, str) and value.strip():
            return value
    return None


def _benchmark_dataset_names(agent_config: object) -> set[str]:
    """The names of the ``type: benchmark`` datasets an agent instance's config declares."""
    if not isinstance(agent_config, Mapping):
        return set()
    try:
        datasets = agent_config.get("datasets")
    except Exception:
        return set()
    names = set()
    for dataset in datasets if isinstance(datasets, Sequence) and not isinstance(datasets, str) else ():
        try:
            if (
                isinstance(dataset, Mapping)
                and dataset.get("type") == "benchmark"
                and isinstance(dataset.get("name"), str)
            ):
                names.add(dataset["name"])
        except Exception:
            # An unresolvable interpolation names no benchmark.
            continue
    return names


def _is_shipped_benchmark(name: str) -> bool:
    """Whether Gym ships a benchmark of this name.

    Any other ``type: benchmark`` dataset adds no task source: a task-folder run's config declares its taskset as one,
    and preparation already noted where those tasks came from. Rows from anything else are ``jsonl`` (see
    `build_run_parameters`).
    """
    return name in _shipped_names(_BENCHMARKS_DIR) and _DATASET_NAME.fullmatch(name) is not None


def task_folder_source(*, entry: str | None, source: str | None, ref: str | None) -> tuple[str, str]:
    """A prepared task-folder dataset as ``(task source, dataset name)``.

    ``entry`` is the committed dataset entry the run named (such as ``terminal_bench_4``), ``source`` and ``ref``
    the dataset's ``manifest.toml`` record. An entry Gym ships is a ``gym_benchmark`` named by the entry. A dataset
    from Harbor's public registry is named ``<dataset>@<version>``. Anything else is named ``custom``: a package-store
    name may be private to its owner.
    """
    if entry is not None and entry in _shipped_names(_TASK_FOLDER_ENTRIES_DIR) and _DATASET_NAME.fullmatch(entry):
        return "gym_benchmark", entry
    task_source = _TASK_FOLDER_SOURCES.get(source or "local", "task_folder")
    if task_source == "harbor_registry" and ref and ref.startswith(_HARBOR_REF_PREFIX):
        name = ref[len(_HARBOR_REF_PREFIX) :]
        if not _DATASET_NAME.fullmatch(name):
            # A version the pattern does not admit, such as a digest: the dataset name alone.
            name = name.partition("@")[0]
        if _DATASET_NAME.fullmatch(name):
            return task_source, name
    return task_source, _CUSTOM


def _note_task_source(source: str, dataset_name: str, *, taskset: str | None = None) -> None:
    if source not in TASK_SOURCES:
        raise ValueError(f"Unknown gym_run task source: {source!r}")
    run = _current_run()
    with _run_lock:
        if run is not None:
            run.task_sources.add(source)
            run.dataset_names.add(dataset_name)
            if taskset is not None:
                run.prepared_tasksets.add(taskset)
        else:
            _pending_task_sources.setdefault(os.getpid(), set()).add((source, dataset_name))
            if taskset is not None:
                _pending_tasksets.setdefault(os.getpid(), set()).add(taskset)


def note_task_folders(*, taskset: str, entry: str | None, source: str | None, ref: str | None) -> None:
    """Add the task-folder dataset prepared as ``taskset`` to this process's run (see `task_folder_source`). Never
    raises.

    May be called before the run begins: a ``gym eval run <target>`` prepares its tasks before it starts the servers.
    """
    try:
        if telemetry_enabled():
            _note_task_source(*task_folder_source(entry=entry, source=source, ref=ref), taskset=taskset)
    except Exception:
        logger.debug("Unable to note the task source for usage telemetry", exc_info=True)


def note_run_components(global_config_dict: Mapping) -> None:
    """Add the configured resources servers, environment servers, agents, model server types, model names and
    benchmarks to the open run.

    Takes a Gym global config: each top-level server instance maps a server type to ``{<name>: <config>}``. Never
    raises.
    """
    run = _current_run()
    if run is None:
        return
    try:
        top_level_keys = list(global_config_dict)
    except Exception:
        logger.debug("Unable to read the config for usage telemetry", exc_info=True)
        return
    resources_servers, environment_servers, agent_harnesses = set(), set(), set()
    model_server_types, model_names, benchmarks = set(), set(), set()
    for key in top_level_keys:
        try:
            instance = global_config_dict[key]
            if not isinstance(instance, Mapping):
                continue
            for server_type, names in (
                (_RESOURCES_SERVERS_DIR, resources_servers),
                (_ENVIRONMENT_SERVERS_DIR, environment_servers),
                (_AGENTS_DIR, agent_harnesses),
            ):
                servers = instance.get(server_type)
                if isinstance(servers, Mapping):
                    names.update(bucket_component_name(server_type, str(name)) for name in servers)
            agents = instance.get(_AGENTS_DIR)
            if isinstance(agents, Mapping):
                for agent_config in agents.values():
                    benchmarks.update(_benchmark_dataset_names(agent_config))
            models = instance.get(_MODELS_DIR)
            if isinstance(models, Mapping):
                for name in models:
                    model_server_types.add(bucket_component_name(_MODELS_DIR, str(name)))
                    model_name = _model_name(models[name])
                    if model_name is not None:
                        model_names.add(sanitize_model_name(model_name))
        except Exception:
            # One unreadable entry, such as a missing value, leaves the others.
            logger.debug("Unable to read config entry %r for usage telemetry", key, exc_info=True)
    with _run_lock:
        run.resources_servers |= resources_servers
        run.environment_servers |= environment_servers
        run.agent_harnesses |= agent_harnesses
        run.model_server_types |= model_server_types
        run.model_names |= model_names
    for name in sorted(benchmarks - run.prepared_tasksets):
        if _is_shipped_benchmark(name):
            _note_task_source("gym_benchmark", name)


def run_active() -> bool:
    """Whether this process has an open run record, so callers can skip counting work when telemetry is off."""
    return _current_run() is not None


def note_run_rollouts(*, task_count: int, rollout_count: int, concurrency: int | None) -> None:
    """Add one dispatch's tasks and rollouts to the open run. ``concurrency`` is its in-flight limit, None if unbounded."""
    run = _current_run()
    if run is None:
        return
    with _run_lock:
        run.task_count += task_count
        run.rollout_count += rollout_count
        if concurrency is not None:
            run.concurrency = max(run.concurrency, concurrency)


def run_status(exc: BaseException | None) -> str:
    """The ``taskStatus`` of a run that ended with ``exc`` (None when it ended normally)."""
    if exc is None:
        return "success"
    if isinstance(exc, KeyboardInterrupt):
        return "interrupted"
    if isinstance(exc, SystemExit):
        code = _exit_code(exc)
        return "success" if code == 0 else "interrupted" if code in _INTERRUPTED_EXIT_CODES else "failure"
    return "failure"


def _training_library() -> str:
    """A training library loaded in this process, else the one an integration declares, else ``undefined``."""
    detected = next((name for name in _DETECTED_TRAINING_LIBRARIES if name in sys.modules), None)
    if detected is not None:
        return detected
    declared = os.environ.get(TRAINING_LIB_ENV_VAR, "").strip().lower()
    return declared if declared in _TRAINING_LIBRARIES else "undefined"


def _sorted_values(values: set[str]) -> list[str]:
    return sorted(values)[:_MAX_LIST_VALUES]


def build_run_parameters(run: _Run, *, status: str) -> dict[str, object]:
    """The ``gym_run`` event fields. Every field is required by the registered schema."""
    return {
        "nemoSource": NEMO_SOURCE,
        "deploymentType": deployment_type(default="library" if run.entry_point == "library" else "cli"),
        "taskStatus": status,
        "entryPoint": run.entry_point,
        "trainingLib": _training_library(),
        "resourcesServers": _sorted_values(run.resources_servers),
        "environmentServers": _sorted_values(run.environment_servers),
        "agentHarnesses": _sorted_values(run.agent_harnesses),
        "modelServerTypes": _sorted_values(run.model_server_types),
        "modelNames": _sorted_values(run.model_names),
        # Rows a run dispatched without a benchmark or task folders naming them came from another dataset.
        "taskSources": _sorted_values(run.task_sources or ({"jsonl"} if run.rollout_count else set())),
        "datasetNames": _sorted_values(run.dataset_names or ({_CUSTOM} if run.rollout_count else set())),
        "taskCount": run.task_count,
        "rolloutCount": run.rollout_count,
        "concurrency": run.concurrency,
        "durationSec": max(0.0, round(time.monotonic() - run.started, 3)),
        "isCi": _is_ci(),
        "installSource": install_source(),
        "pythonVersion": f"{sys.version_info.major}.{sys.version_info.minor}",
        "os": _os_family(),
    }


def record_library_run(status: str | None = None) -> None:
    """Send this process's ``gym_run`` event if it is a ``library`` run; a CLI command records its own run.

    ``status`` defaults to the outcome of the exception being handled, if any, so a ``shutdown()`` in a ``finally``
    block reports the failure that is unwinding. Sent once; later calls do nothing. Never raises.
    """
    run = _current_run()
    if run is None or run.entry_point != "library":
        return
    _record_run(status if status is not None else run_status(sys.exc_info()[1]))


def _record_run(status: str) -> None:
    """Send this process's ``gym_run`` event, once; later calls do nothing. Never raises."""
    try:
        if not telemetry_enabled() or telemetry_endpoint() is None:
            return
        with _run_lock:
            run = _current_run()
            if run is None:
                return
            run.recorded = True
            # A copy, so the parameters are built outside the lock while dispatches may still add to the original.
            run = replace(
                run,
                resources_servers=set(run.resources_servers),
                environment_servers=set(run.environment_servers),
                agent_harnesses=set(run.agent_harnesses),
                model_server_types=set(run.model_server_types),
                model_names=set(run.model_names),
                task_sources=set(run.task_sources),
                dataset_names=set(run.dataset_names),
            )
        parameters = build_run_parameters(run, status=status)
        install_id, _ = get_or_create_install_id()
        send_event(build_payload(event_name=RUN_EVENT_NAME, parameters=parameters, session_id=install_id))
    except Exception:
        logger.debug("Unable to record usage telemetry", exc_info=True)


def _record_run_at_exit() -> None:
    # Nothing tells Gym how a library caller's process ended.
    record_library_run("undefined")
