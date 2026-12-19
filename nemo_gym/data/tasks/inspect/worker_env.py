# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Python environment and process settings of an Inspect worker.

An Inspect worker is the process that imports ``inspect_ai`` and an eval's code. It has its own Python environment,
because Inspect's model client and Gym need different versions of the ``openai`` package. It is started with a
small, explicit set of environment variables, so no model API key of the Gym process reaches eval code; the Hugging
Face token is passed, because a dataset download needs it. Nothing in the folder ``gym`` is run from, or in the
folder its results go to, is imported or read as settings by a worker.
"""

import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from nemo_gym import PARENT_DIR


# The module the worker runs as (``python -m inspect_worker <command>``), found on PYTHONPATH.
WORKER_MODULE = "inspect_worker"
# Overrides where worker environments are built; default: the user's cache folder (``worker_environments_root``).
WORKER_ENVS_DIR_ENV = "NEMO_GYM_INSPECT_WORKERS_DIR"

# The model address of a worker that only loads a task (prepare, metrics): the discard port, which accepts nothing.
NO_MODEL_BASE_URL = "http://127.0.0.1:9/v1"
# How long a worker asked to end has before its process group is killed.
WORKER_GROUP_GRACE_S = 5.0

# Variables of the Gym process a worker keeps: where to find programs and certificates, proxies, and the Hugging
# Face settings a dataset download needs. Everything else, API keys included, is left out.
_INHERITED = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TZ",
    "USER",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "HF_TOKEN",
    "HF_ENDPOINT",
    "HF_HUB_OFFLINE",
    "HF_DATASETS_OFFLINE",
)

# Variables of the Gym process the installer that builds a worker environment keeps, besides uv's own settings:
# where to find programs, its cache and certificates, proxies, and the agent a package address over SSH needs.
# Everything else, API keys included, is left out, because installing a package can run that package's build code.
_INSTALLER_INHERITED = (
    *(name for name in _INHERITED if not name.startswith("HF_")),
    "HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "ALL_PROXY",
    "all_proxy",
    "SSH_AUTH_SOCK",
)
# uv settings that would bring back a configuration file or a project folder the installer is run without.
# Left out: settings that point uv at configuration, and settings that change which versions are installed. An
# environment is named by its requirements alone, so nothing outside them may change what it holds.
_INSTALLER_UV_EXCLUDED = (
    "UV_CONFIG_FILE",
    "UV_NO_CONFIG",
    "UV_PROJECT",
    "UV_WORKING_DIR",
    "UV_ENV_FILE",
    "UV_OVERRIDE",
    "UV_CONSTRAINT",
    "UV_BUILD_CONSTRAINT",
    "UV_EXCLUDE_NEWER",
    "UV_EXCLUDE_NEWER_PACKAGE",
    "UV_UPGRADE",
    "UV_UPGRADE_PACKAGE",
    "UV_NO_SOURCES",
    "UV_RESOLUTION",
    "UV_PRERELEASE",
    "UV_FORK_STRATEGY",
)


class WorkerEnvError(RuntimeError):
    """An Inspect worker environment could not be built, or a worker did not answer as expected."""


def worker_source_dir() -> Path:
    """The folder that holds the worker's code: the ``inspect`` Environment Server's."""
    return PARENT_DIR / "environment_servers" / "inspect"


def worker_requirements_file() -> Path:
    return worker_source_dir() / "worker-requirements.txt"


def worker_command(python: str | os.PathLike[str], command: str) -> list[str]:
    """The command line of one worker; ``worker_environment`` supplies the PYTHONPATH it needs.

    ``-P`` keeps the directory the worker is started from off its import path. Without it a folder named
    ``inspect_ai`` or ``openai`` where the user runs ``gym`` would be imported, on the host, before any trust check.
    ``-s`` keeps the user site-packages folder off it too: a Python outside a virtual environment looks for that
    folder under HOME, which is the worker's private folder. Start the worker in a folder made by
    ``fresh_worker_home``.
    """
    return [str(python), "-P", "-s", "-m", WORKER_MODULE, command]


def fresh_worker_home(home: Path) -> Path:
    """Make ``home`` an empty private folder for one worker, and return it.

    Whatever was there is removed first, so nothing put there before the run is read by the worker as settings
    or imported. An empty ``.env`` is written, because Inspect loads the first ``.env`` it finds from its working
    directory upwards: this one ends the search, so a ``.env`` in a folder above, such as the one ``gym`` is run
    from, never reaches eval code.
    """
    home = Path(home)
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True)
    (home / ".env").write_text("", encoding="utf-8")
    return home


def worker_environments_root() -> Path:
    """Where worker environments and the shared download cache live: ``NEMO_GYM_INSPECT_WORKERS_DIR``, else
    ``nemo-gym/inspect-workers`` in the user's cache folder.

    Never under the folder ``gym`` is run from: an environment found there is used as is, so a folder a user
    only changed into could supply the Python that runs.
    """
    override = os.environ.get(WORKER_ENVS_DIR_ENV)
    if override:
        return Path(override).resolve()
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return (Path(cache) / "nemo-gym" / "inspect-workers").resolve()


def shared_cache_dir() -> Path:
    """Where workers keep what they download, shared by every worker so a dataset is fetched once."""
    return worker_environments_root() / "cache"


def worker_environment(*, home: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment variables of a worker whose private folder is ``home``.

    Inspect writes traces and a response cache under the user's home whatever its log folder is, so each worker
    gets a home of its own, removed with the worker. Downloaded datasets stay in folders all workers share: the
    Hugging Face cache of the Gym process, and one folder for the eval packages' own caches.
    """
    home = Path(home).resolve()
    cache = shared_cache_dir().resolve()
    env = {name: os.environ[name] for name in _INHERITED if name in os.environ}
    env.update(
        HOME=str(home),
        XDG_DATA_HOME=str(home / "xdg-data"),
        XDG_CACHE_HOME=str(home / "xdg-cache"),
        XDG_CONFIG_HOME=str(home / "xdg-config"),
        # A response answered from Inspect's cache never reaches the Model Server, so the cache is never shared.
        INSPECT_CACHE_DIR=str(home / "inspect-cache"),
        HF_HOME=os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface"),
        INSPECT_EVALS_CACHE_DIR=os.environ.get("INSPECT_EVALS_CACHE_DIR") or str(cache / "inspect_evals"),
        # Workers share the download folders above, so they load one task one at a time (the worker's
        # ``task_load_lock``): an eval's loader is written for one process.
        NEMO_GYM_INSPECT_LOAD_LOCK_DIR=str(cache / "load-locks"),
        PYTHONPATH=str(worker_source_dir()),
        # Some evals build a model client when they load, before any sample runs. These let the client be built;
        # the address answers nothing, so a model call made while loading fails at once and never reaches a
        # provider. A worker that serves samples gets the real addresses in ``extra``.
        OPENAI_API_KEY="nemo-gym",
        OPENAI_BASE_URL=NO_MODEL_BASE_URL,
        GYM_API_KEY="nemo-gym",
        GYM_BASE_URL=NO_MODEL_BASE_URL,
        GYMJUDGE_API_KEY="nemo-gym",
        GYMJUDGE_BASE_URL=NO_MODEL_BASE_URL,
        PYTHONUNBUFFERED="1",
        # The same string hashing in every worker, so samples an eval builds from a set come in the same order.
        PYTHONHASHSEED="0",
        DO_NOT_TRACK="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    env.update(extra or {})
    # The worker's model calls go to this server on this machine: never through a proxy the environment names.
    direct = {"127.0.0.1", "localhost", "::1"}
    direct.update(
        host for name, value in env.items() if name.endswith("_BASE_URL") and (host := urlsplit(value).hostname)
    )
    for name in ("NO_PROXY", "no_proxy"):
        named = [item for item in env.get(name, "").split(",") if item.strip()]
        env[name] = ",".join(named + sorted(direct - set(named)))
    return env


def redact_credentials(text: str) -> str:
    """``text`` without the user name and password or token of any URL in it.

    A requirement can name an index or a repository with a credential in its address; a build error quotes the
    command and the installer's output, which reach the terminal, logs and failure rows.
    """
    return re.sub(r"(?<=://)[^/\s'\"]+@", "***@", text)


def installer_environment() -> dict[str, str]:
    """The environment variables of the installer that builds a worker environment.

    uv's own settings (``UV_*``, such as a package index and its credentials) are kept, so an index mirror named
    in the environment still applies. Settings that change which versions are installed (an override or
    constraint file, a resolution strategy) are not: an environment is reused by its requirements alone. No model
    API key of the Gym process is kept.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if name in _INSTALLER_INHERITED or (name.startswith("UV_") and name not in _INSTALLER_UV_EXCLUDED)
    }


def ensure_worker_python(packages: Sequence[str] = ()) -> Path:
    """The Python of a worker environment that holds the tested ``inspect_ai`` and ``packages``, built on first use.

    One environment per set of packages, under ``worker_environments_root``. Concurrent callers share one build;
    a failed build raises and leaves no marker, so a later call tries again.

    The installer reads no configuration file (``uv.toml``, ``pyproject.toml``) and runs in the folder the
    environments live in, with the variables of ``installer_environment``: nothing in the folder ``gym`` is run
    from can change which packages are installed, and a package's build code finds no model API key.
    """
    requirements = worker_requirements_file()
    wanted = sorted(set(packages))
    digest = hashlib.sha256(
        json.dumps([requirements.read_text(encoding="utf-8"), wanted, sys.version_info[:2]]).encode("utf-8")
    ).hexdigest()[:12]
    root = worker_environments_root()
    venv = root / f"env-{digest}"
    python = venv / "bin" / "python"
    marker = venv / ".nemo-gym-inspect-worker-ready"
    if marker.is_file() and python.exists():
        return python
    uv = shutil.which("uv")
    if uv is None:
        raise WorkerEnvError(
            "Building an Inspect worker environment needs `uv` on PATH. Install uv, or build an environment "
            f"yourself (`pip install -r {requirements}` plus the eval's package) and set worker_python to its Python."
        )
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.is_file() and python.exists():
            return python
        shutil.rmtree(venv, ignore_errors=True)
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        steps = [
            [uv, "venv", "--no-config", "--quiet", "--python", version, str(venv)],
            [
                uv,
                "pip",
                "install",
                "--no-config",
                "--quiet",
                "--python",
                str(python),
                "-r",
                str(requirements),
                *wanted,
            ],
        ]
        environment = installer_environment()
        for step in steps:
            done = subprocess.run(step, capture_output=True, text=True, errors="replace", cwd=root, env=environment)
            if done.returncode != 0:
                shutil.rmtree(venv, ignore_errors=True)
                raise WorkerEnvError(
                    "Could not build the Inspect worker environment. This command failed:\n"
                    f"  {redact_credentials(shlex.join(step))}\n"
                    # Redacted before it is cut: a cut inside an address would hide where its credential starts.
                    f"{redact_credentials((done.stderr or done.stdout or '').strip())[-2000:]}"
                )
        marker.write_text(
            json.dumps({"packages": [redact_credentials(entry) for entry in wanted]}) + "\n", encoding="utf-8"
        )
    return python


def signal_worker_group(pid: int, signal_number: int) -> None:
    """Send a signal to every process in the group of the worker ``pid``, which must lead a group of its own.

    A worker started with ``start_new_session=True`` leads one, and the processes an eval starts stay in it unless
    they leave on purpose. A group that has already ended is not an error.
    """
    try:
        os.killpg(pid, signal_number)
    except (ProcessLookupError, PermissionError):
        # No process is left in the group; where only an exited worker not yet waited for is, macOS says EPERM.
        pass


def read_worker_messages(output: str) -> list[dict[str, Any]]:
    """The JSON-line messages a worker wrote; a line that is not JSON is a protocol error."""
    messages = []
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            messages.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise WorkerEnvError(f"The Inspect worker wrote a line that is not a message: {line[:200]!r}") from error
    return messages


def run_worker_command(
    python: str | os.PathLike[str],
    command: str,
    settings: Mapping[str, Any],
    *,
    home: Path,
    timeout_s: float | None = None,
) -> list[dict[str, Any]]:
    """Run a one-shot worker command (``prepare`` or ``metrics``) and return its messages.

    The worker's own output goes to ``<home>/worker.log``; its last lines are quoted when it fails without a
    message. The worker runs in a process group of its own, and every process left in that group is ended when
    the command returns, raises or passes ``timeout_s``, so nothing the eval started outlives the command.
    """
    fresh_worker_home(home)
    log_path = home / "worker.log"
    with log_path.open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                worker_command(python, command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                env=worker_environment(home=home),
                cwd=home,
                text=True,
                errors="replace",
                start_new_session=True,
            )
        except OSError as error:
            raise WorkerEnvError(f"Could not start the Inspect worker with {python}: {error}") from error
        with process:
            try:
                output, _ = process.communicate(json.dumps(settings) + "\n", timeout=timeout_s)
            except subprocess.TimeoutExpired as error:
                # Asked to end first, so the worker can flush its log; the group is killed below either way.
                signal_worker_group(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=WORKER_GROUP_GRACE_S)
                except subprocess.TimeoutExpired:
                    pass
                raise WorkerEnvError(f"The Inspect worker did not finish `{command}` in {timeout_s:.0f} s") from error
            finally:
                signal_worker_group(process.pid, signal.SIGKILL)
    messages = read_worker_messages(output or "")
    if not messages:
        tail = log_path.read_text(encoding="utf-8", errors="replace").strip()[-2000:]
        raise WorkerEnvError(f"The Inspect worker exited with code {process.returncode} and no message:\n{tail}")
    return messages
