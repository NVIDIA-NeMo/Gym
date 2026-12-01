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
anything else.

Nothing here may slow down or fail a Gym command: events are handed to a detached child process that posts
them, and every error is swallowed and logged at debug level. Every event handed to that process is also appended to
a local log next to the install ID (``sent_events_log_path()``), so anyone can see exactly what Gym sent.

Environment variables:

- ``DO_NOT_TRACK``: any truthy value turns telemetry off.
- ``NEMO_TELEMETRY_ENABLED``: ``true``/``false`` turns telemetry on or off; unset uses the default below.
- ``NEMO_TELEMETRY_ENDPOINT``: overrides the endpoint (HTTPS, or HTTP on localhost for testing).
- ``NEMO_DEPLOYMENT_TYPE``: a registered deployment type, such as ``nvidia-internal`` for NVIDIA's own runs.
"""

import json
import logging
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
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
SCHEMA_VERSION = "1.14"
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
    if isinstance(exc, KeyboardInterrupt) or exit_code in _INTERRUPTED_EXIT_CODES:
        task_status = "interrupted"
    elif exit_code == 0 and exc is None:
        task_status = "success"
    else:
        task_status = "failure"
    return {
        "nemoSource": NEMO_SOURCE,
        "deploymentType": deployment_type(default="cli"),
        "taskStatus": task_status,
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


def _exit_code(exc: SystemExit) -> int:
    if exc.code is None:
        return 0
    if isinstance(exc.code, int):
        return exc.code
    # sys.exit("message") prints the message and exits with status 1.
    return 1


@contextmanager
def cli_command_telemetry(command: str) -> Iterator[None]:
    """Time the wrapped CLI command and record its outcome, re-raising anything it raises."""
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
        record_cli_command(command=command, exit_code=exit_code, exc=error, duration_sec=time.monotonic() - started)
