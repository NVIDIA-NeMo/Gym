# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
Singularity/Apptainer environment for running tasks on HPC clusters.

This environment converts Docker images to Singularity .sif format and
runs a FastAPI server inside the container to handle command execution.
"""

import asyncio
import asyncio.subprocess
import fcntl
import hashlib
import json
import os
import posixpath
import shutil
import signal
import socket
import subprocess
import tempfile
import urllib.parse
from collections.abc import Iterable, Mapping
from pathlib import Path

import httpx
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import EnvironmentPaths, TrialPaths


# [CUSTOM] SHA-256 of the task test runners that _harden_verifier_tests replaces: the
# datagen-flash universal runner (Nemotron-Terminal-Synthetic-Tasks), shared by every task
# of the agentic mix. Any other test.sh runs unchanged.
_KNOWN_TEST_RUNNERS_SHA256 = frozenset({"d5f0f385ea3becba62eae7b657c827effb6b9466cc7534880b07f7d7253c4962"})
# [CUSTOM] Starts pytest for _HARDENED_TEST_RUNNER, under `python3 -P -s`. The pytest plugins
# are the ones found before the agent's user site joins sys.path (the image's and those the
# verifier installed); plugin autoloading is off only while this pytest configures itself, so
# processes the tests start see the environment unchanged.
_PYTEST_RUNNER = """\
import importlib.metadata, os, site, sys

plugins = sorted({ep.value.split(":")[0] for ep in importlib.metadata.entry_points(group="pytest11")})
sys.path += [site.getusersitepackages(), os.getcwd()]
autoload = os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD")
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
import pytest


class RestoreAutoload:
    @pytest.hookimpl(tryfirst=True)
    def pytest_configure(self, config):
        if autoload is None:
            os.environ.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
        else:
            os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = autoload


args = [arg for plugin in plugins for arg in ("-p", plugin)] + sys.argv[1:]
raise SystemExit(pytest.main(args, plugins=[RestoreAutoload()]))
"""
# [CUSTOM] What _harden_verifier_tests puts in place of a known runner: the same steps,
# messages and reward, with pip and pytest run so that nothing the agent wrote stands in for
# the verifier's own tools (see _prepare_verifier_upload).
_HARDENED_TEST_RUNNER = (
    r"""#!/bin/bash

# Universal test runner for datagen-flash tasks
# This script installs test dependencies and runs pytest
# [harbor_agent] Hardened copy written by SingularityEnvironment._harden_verifier_tests.

set -e

# Check if we're in a valid working directory
if [ "$PWD" = "/" ]; then
    echo "Error: No working directory set. Please set a WORKDIR in your Dockerfile before running this script."
    exit 1
fi

# pip runs with a new, empty $HOME: it reads none of the agent's pip configuration and does
# not see the agent's user site, so a package planted there cannot pass for "already
# satisfied". What the image lacks is installed in that new user site (on PYTHONPATH below).
VERIFIER_HOME="$(mktemp -d /tmp/verifier_home.XXXXXXXX)"
VERIFIER_SITE="$(HOME="$VERIFIER_HOME" python3 -I -c 'import site; print(site.getusersitepackages())')"

# Install pytest and CTRF plugin (the images already have both: pip leaves them there)
echo "Installing pytest..."
HOME="$VERIFIER_HOME" pip install --break-system-packages --quiet pytest pytest-json-ctrf

# Install additional test dependencies if specified
# Format: One package per line in /tests/test_requirements.txt
if [ -f /tests/test_requirements.txt ]; then
    echo "Installing test dependencies from /tests/test_requirements.txt..."
    while IFS= read -r package || [[ -n "$package" ]]; do
        # Skip empty lines and comments
        [[ -z "$package" || "$package" =~ ^# ]] && continue
        echo "  Installing: $package"
        HOME="$VERIFIER_HOME" pip install --break-system-packages "$package" || echo "Warning: Failed to install $package"
    done < /tests/test_requirements.txt
    echo "Test dependencies installed."
fi

# Create logs directory if it doesn't exist
mkdir -p /logs/verifier

# Run pytest with CTRF output format
echo "Running pytest..."
# -P: the working directory is not put first on sys.path; -s: the agent's user site is not
# loaded at startup (no usercustomize.py, no .pth code). The runner appends both at the end of
# sys.path instead: the agent's code and packages stay importable but cannot shadow the
# stdlib, pytest or the image's packages. -c /dev/null and --confcutdir=/tests: no pytest.ini
# or conftest.py from / (writable by the agent) is read; --rootdir=/tests keeps the test ids
# (-rA, ctrf.json) as they were, not relative to /dev.
PYTEST_RUNNER=$(cat <<'PY'
"""
    + _PYTEST_RUNNER
    + r"""PY
)

# Disable set -e for pytest to allow capturing exit code for reward logic
set +e
PYTHONPATH="$VERIFIER_SITE${PYTHONPATH:+:$PYTHONPATH}" python3 -P -s -c "$PYTEST_RUNNER" \
    -c /dev/null --rootdir=/tests --confcutdir=/tests --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
PYTEST_EXIT=$?
set -e

# Write reward based on test result
if [ $PYTEST_EXIT -eq 0 ]; then
  echo "All tests passed!"
  echo 1 > /logs/verifier/reward.txt
else
  echo "Some tests failed."
  echo 0 > /logs/verifier/reward.txt
fi

exit $PYTEST_EXIT
"""
)
# [CUSTOM] Written by SingularityEnvironment.stop() into the trial dir, read by harbor_agent/app.py.
ENVIRONMENT_METRICS_FILENAME = "environment_metrics.json"


class MemoryLimitExceededError(Exception):
    """Raised when a container exceeds its memory limit."""

    pass


def _process_tree(root_pid: int) -> set[int]:
    """PIDs of root_pid and all its descendants, walking /proc/<pid>/task/*/children."""
    pids: set[int] = set()
    to_visit = [root_pid]
    while to_visit:
        current = to_visit.pop()
        if current in pids:
            continue
        pids.add(current)
        try:
            for tid_dir in Path(f"/proc/{current}/task").iterdir():
                try:
                    to_visit.extend(int(c) for c in (tid_dir / "children").read_text().split() if c.isdigit())
                except OSError:
                    pass
        except OSError:
            pass
    return pids


def _process_memory(pid: int) -> int:
    """Memory of one process in bytes: PSS if available, else RSS, else 0."""
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def _process_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return "?"


# [CUSTOM] Network isolation (singularity_network_isolation, see _start_isolated_server).
# Port of the proxy forwarder inside the container: no task uses it (3128 and 8888 are used).
_PROXY_FORWARDER_PORT = 39128
# Where the host's proxy socket is bound, read-only, in the container.
_CONTAINER_NET_DIR = "/.hbnet"
_PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")
_ISOLATED_NO_PROXY = "localhost,127.0.0.1,::1"
# sun_path holds 107 bytes plus the terminator; keep a margin.
_MAX_UNIX_SOCKET_PATH = 100
# [CUSTOM] Host name of the container (--hostname), mapped to loopback in its /etc/hosts.
_CONTAINER_HOSTNAME = "sandbox"
# [CUSTOM] Without --fakeroot, the container's name and $HOME for the host uid (see _passwd_file).
_CONTAINER_USER = "user"
_CONTAINER_HOME = f"/home/{_CONTAINER_USER}"


def _container_identity(fakeroot: bool) -> tuple[str, str]:
    """[CUSTOM] The user and $HOME the container shows: root under --fakeroot, else _CONTAINER_USER.

    Args:
        fakeroot: Whether the container runs with --fakeroot.

    Returns:
        (user name, home directory).
    """
    return ("root", "/root") if fakeroot else (_CONTAINER_USER, _CONTAINER_HOME)


# [CUSTOM] Shell startup files the bootstrap copies into the container's $HOME (the per-trial
# scratch). The images' /etc/bash.bashrc sets PS1 to `\u@\h:\w\$ `, which would show the host
# user and node (`<user>@<node>:/app$`) in every observation. A login shell (tmux runs
# `bash --login`) reads ~/.bash_profile after /etc/profile, an interactive non-login shell reads
# ~/.bashrc after /etc/bash.bashrc: both end with this prompt. The user part is what `whoami`
# shows (_container_identity).
# A login shell reads only the first of ~/.bash_profile, ~/.bash_login and ~/.profile, so
# ~/.bash_profile sources ~/.profile (where installers add PATH or venv lines), then ~/.bashrc,
# whose prompt wins.
_SHELL_PROFILE = "[ -f ~/.profile ] && . ~/.profile\n[ -f ~/.bashrc ] && . ~/.bashrc\n"


def _shell_rc(fakeroot: bool) -> str:
    """[CUSTOM] ~/.bashrc of the container: the fixed prompt `<user>@_CONTAINER_HOSTNAME:<dir>$`.

    Args:
        fakeroot: Whether the container runs with --fakeroot (then the user is root).

    Returns:
        The file's content.
    """
    user, _ = _container_identity(fakeroot)
    return f"PS1='{user}@{_CONTAINER_HOSTNAME}:\\w\\$ '\n"


# [CUSTOM] Variables in which Singularity (or Apptainer) shows host paths in the container: the
# host side of every bind (staging, trial dirs, task files) and the image's path. The
# bootstrap removes them before setup.sh and the server: the agent's shell and the verifier
# inherit the server's environment. (--containall already keeps the host's own variables out.)
_HOST_PATH_ENV_VARS = ("SINGULARITY_BIND", "SINGULARITY_CONTAINER", "APPTAINER_BIND", "APPTAINER_CONTAINER")
# [CUSTOM] Singularity exports PROMPT_COMMAND='PS1="Singularity> "; unset PROMPT_COMMAND' (and
# PS1) into the container. The tmux shell inherits it, and it overwrites the PS1 of ~/.bashrc
# before the first prompt: the bootstrap removes both, so _shell_rc's prompt holds.
_PROMPT_ENV_VARS = ("PROMPT_COMMAND", "PS1")
# [CUSTOM] (image, workdir) -> what SingularityEnvironment._probe_image read in that image. A
# plain result cache per process: a Ray worker runs one trial at a time (n_concurrent_trials=1
# in app.py), and a probe cut short (e.g. cancelled) leaves nothing behind.
_IMAGE_PROBE_CACHE: dict[tuple[str, str], tuple[str, str, str]] = {}
# Separates the outputs of the probe's commands.
_PROBE_SEPARATOR = "--harbor-probe--"


def _host_proxy(environ: Mapping[str, str]) -> urllib.parse.SplitResult | None:
    """[CUSTOM] The proxy the container must reach, from the SINGULARITYENV_ proxy variables.

    harbor_agent/app.py (_container_proxy_env) sets them in the trial's environment. HTTPS
    is preferred; one forwarder serves both schemes, so HTTP and HTTPS must name the same
    proxy.

    Args:
        environ: Environment of the trial (os.environ).

    Returns:
        The parsed proxy URL (credentials included), or None when no proxy is set.

    Raises:
        ValueError: if the variables name different proxies, or a URL lacks host or port.
    """
    urls = [
        environ[f"SINGULARITYENV_{var}"]
        for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
        if environ.get(f"SINGULARITYENV_{var}")
    ]
    if not urls:
        return None
    parsed = [urllib.parse.urlsplit(url) for url in urls]
    if any(not p.hostname or not p.port for p in parsed):
        raise ValueError("The proxy URL must include a host and a port")
    if len({(p.hostname, p.port) for p in parsed}) > 1:
        raise ValueError("HTTP and HTTPS proxies differ: a network-isolated container can reach only one")
    return parsed[0]


def _isolated_proxy_env(proxy: urllib.parse.SplitResult) -> dict[str, str]:
    """[CUSTOM] SINGULARITYENV_ proxy variables pointing at the forwarder in the container.

    The credentials of the real proxy are kept: the forwarders relay bytes, the proxy still
    authenticates the client.

    Args:
        proxy: The real proxy (see _host_proxy).

    Returns:
        SINGULARITYENV_<var> for the four proxy variables (127.0.0.1:_PROXY_FORWARDER_PORT)
        and for NO_PROXY/no_proxy (loopback only).
    """
    userinfo = proxy.netloc.rpartition("@")[0]
    url = f"http://{userinfo + '@' if userinfo else ''}127.0.0.1:{_PROXY_FORWARDER_PORT}"
    env = {f"SINGULARITYENV_{var}": url for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
    env.update({f"SINGULARITYENV_{var}": _ISOLATED_NO_PROXY for var in ("NO_PROXY", "no_proxy")})
    return env


def _hosts_file(hostname: str) -> str:
    """[CUSTOM] /etc/hosts for a network-isolated container.

    The images' /etc/hosts is empty (the host's is not bound: --no-mount bind-paths) and the
    cluster DNS resolved `localhost`; without network that fails, and so would every test
    reaching a server on http://localhost. The container's hostname maps to loopback too, the
    only address the container has.

    Args:
        hostname: What gethostname() returns in the container (_CONTAINER_HOSTNAME).

    Returns:
        The file's content.
    """
    names = list(dict.fromkeys(["localhost", "localhost.localdomain", hostname, hostname.split(".")[0]]))
    return f"127.0.0.1\t{' '.join(names)}\n::1\tlocalhost ip6-localhost ip6-loopback\n"


def _image_entries(image_file: str, drop_ids: set[int]) -> list[str]:
    """[CUSTOM] The entries of an image's /etc/passwd or /etc/group that the container keeps.

    Dropped: malformed lines, _CONTAINER_USER, and the ids in drop_ids, i.e. the host user's,
    which Singularity adds (cluster user name and home, project group names).

    Args:
        image_file: The file as Singularity shows it in the image (_probe_image).
        drop_ids: The uids (passwd) or gids (group) of the host user.

    Returns:
        The lines kept, in their order.
    """
    kept = []
    for line in image_file.splitlines():
        fields = line.split(":")
        if len(fields) < 4 or not fields[2].isdigit() or fields[0] == _CONTAINER_USER:
            continue
        if int(fields[2]) not in drop_ids:
            kept.append(line)
    return kept


def _passwd_file(uid: int, gid: int, image_passwd: str = "") -> str:
    """[CUSTOM] /etc/passwd for a container without --fakeroot: the host uid is _CONTAINER_USER.

    Singularity adds the host user's entry (cluster user name, host home) to the image's
    /etc/passwd, so `whoami`, `id`, `ls -l` and `~` would show the cluster user. The image's
    own accounts (www-data, ...) are kept; root and nobody are added if the image lacks them.

    Args:
        uid: The host uid the container runs as.
        gid: Its primary gid.
        image_passwd: The image's /etc/passwd ("" if unknown: only root, nobody and the host uid).

    Returns:
        The file's content.
    """
    lines = _image_entries(image_passwd, {uid})
    names = {line.split(":")[0] for line in lines}
    defaults = ["root:x:0:0:root:/root:/bin/bash", "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin"]
    lines = [d for d in defaults if d.split(":")[0] not in names] + lines
    lines.append(f"{_CONTAINER_USER}:x:{uid}:{gid}::{_CONTAINER_HOME}:/bin/bash")
    return "\n".join(lines) + "\n"


def _group_file(gid: int, supplementary_gids: Iterable[int] = (), image_group: str = "") -> str:
    """[CUSTOM] /etc/group to go with _passwd_file: the primary gid is _CONTAINER_USER.

    The image's own groups are kept, except the host user's (project names), which Singularity
    adds. The host user's supplementary groups get neutral names (group<gid>): without a name,
    `groups` prints "cannot find name for group ID" on stderr, and the images'
    /etc/bash.bashrc runs it at the start of every interactive shell.

    Args:
        gid: The host user's primary gid.
        supplementary_gids: The host user's other gids (os.getgroups()).
        image_group: The image's /etc/group ("" if unknown).

    Returns:
        The file's content.
    """
    host_gids = {gid, *supplementary_gids} - {0, 65534}
    lines = _image_entries(image_group, host_gids)
    names = {line.split(":")[0] for line in lines}
    lines = [d for d in ("root:x:0:", "nogroup:x:65534:") if d.split(":")[0] not in names] + lines
    lines.append(f"{_CONTAINER_USER}:x:{gid}:")
    for extra in sorted(host_gids - {gid}):
        lines.append(f"group{extra}:x:{extra}:{_CONTAINER_USER}")
    return "\n".join(lines) + "\n"


def _identity_args(identity_dir: Path, fakeroot: bool) -> list[str]:
    """[CUSTOM] `singularity exec` options that hide the node and the cluster user.

    Used on both server paths: `--hostname _CONTAINER_HOSTNAME` and a read-only /etc/hosts
    mapping it to loopback, plus /etc/passwd and /etc/group without --fakeroot. _start_server
    writes the files into identity_dir, which is not mounted in the container: in the staging
    directory, mounted writable at /staging, the agent (and so the verifier's view) could
    change them through it.

    Args:
        identity_dir: The host directory holding the files.
        fakeroot: Whether the container runs with --fakeroot (then the user is root).

    Returns:
        The options.
    """
    files = ["hosts"] if fakeroot else ["hosts", "passwd", "group"]
    binds = [arg for name in files for arg in ("-B", f"{identity_dir / name}:/etc/{name}:ro")]
    return ["--hostname", _CONTAINER_HOSTNAME, *binds]


def _rmtree_writable(path: Path) -> None:
    """[CUSTOM] Remove a directory tree, making read-only directories writable on the way.

    The agent can leave read-only (555) or unreadable (000) directories, and files copied from
    the task store keep their modes: rmtree(ignore_errors=True) would leave their contents
    behind. Everything in the scratch belongs to this user, so a chmod is enough. An
    unreadable directory is removed recursively from the handler, since retrying the failed
    open would not make rmtree descend into it. Remaining errors are ignored.

    Args:
        path: The directory to remove.
    """

    def make_writable_and_retry(func, failed_path, _exc) -> None:
        try:
            os.chmod(os.path.dirname(failed_path), 0o700)
            if os.path.isdir(failed_path) and not os.path.islink(failed_path):
                os.chmod(failed_path, 0o700)
                if func is not os.rmdir:
                    shutil.rmtree(failed_path, onexc=make_writable_and_retry)
                    return
            func(failed_path)
        except OSError:
            pass

    shutil.rmtree(path, onexc=make_writable_and_retry)


def _resolve_dockerfile_workdir(dockerfile: Path) -> str | None:
    """[CUSTOM] The WORKDIR of a Dockerfile's last stage, as an absolute normalized path.

    A relative WORKDIR is relative to the previous one, as in Docker (`/` at the start of each
    stage). Variables (`WORKDIR $APP_HOME`) are not expanded, so such a value raises.

    Args:
        dockerfile: The Dockerfile.

    Returns:
        The workdir, or None if the last stage sets none.

    Raises:
        ValueError: if the WORKDIR has a variable.
    """
    workdir: str | None = None
    for line in dockerfile.read_text().splitlines():
        line = line.strip()
        keyword = line.split(None, 1)[0].upper() if line else ""
        if keyword == "FROM":
            workdir = None
        elif keyword == "WORKDIR" and len(line.split(None, 1)) == 2:
            value = line.split(None, 1)[1].strip().strip("\"'")
            if "$" in value:
                raise ValueError(f"WORKDIR {value!r} has a variable, which is not expanded")
            workdir = posixpath.normpath(posixpath.join(workdir or "/", value))
    return workdir


class _ProxyForwarder:
    """[CUSTOM] Host side of a network-isolated container's proxy path: unix socket -> proxy.

    The socket is bound read-only into the container, where the exec server relays
    127.0.0.1:_PROXY_FORWARDER_PORT to it. Runs in the trial's event loop, one per container.
    Measured on a compute node (2026-12-02): one 210 MB download at 109 MB/s used 11% of a
    core; 8 containers downloading at once reached 117 MB/s in total (the proxy's limit)
    with at most 1.4 ms of event-loop delay.

    Attributes:
        refused: Connections closed because max_connections were already being relayed.
    """

    _BUFFER_SIZE = 262144

    def __init__(self, path: Path, host: str, port: int, max_connections: int = 128):
        """Configure the forwarder; start() creates the socket.

        Args:
            path: Unix socket to create (its directory is bound into the container).
            host: Proxy host.
            port: Proxy port.
            max_connections: Connections relayed at once; further ones are closed.
        """
        self._path = path
        self._host = host
        self._port = port
        self._max_connections = max_connections
        self._server: asyncio.Server | None = None
        self._active = 0
        self.refused = 0

    async def start(self) -> None:
        """Create the unix socket and start accepting connections."""
        self._server = await asyncio.start_unix_server(self._handle, path=str(self._path))

    async def _pump(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Copy reader to writer until EOF, then half-close writer so the peer sees it.

        Args:
            reader: Stream to read from.
            writer: Stream to write to; its write side is closed at the end.
        """
        try:
            while data := await reader.read(self._BUFFER_SIZE):
                writer.write(data)
                await writer.drain()
        except OSError:
            pass
        finally:
            try:
                if writer.can_write_eof():
                    writer.write_eof()
            except (OSError, RuntimeError):
                pass

    async def _handle(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        """Relay one container connection to the proxy, in both directions.

        The client is closed without an answer when the limit is reached or the proxy
        cannot be reached within 10 seconds.

        Args:
            client_reader: Reader of the container's connection.
            client_writer: Writer of the container's connection.
        """
        if self._active >= self._max_connections:
            self.refused += 1
            client_writer.close()
            return
        self._active += 1
        upstream_writer = None
        try:
            upstream_reader, upstream_writer = await asyncio.wait_for(
                asyncio.open_connection(self._host, self._port), timeout=10
            )
            await asyncio.gather(
                self._pump(client_reader, upstream_writer), self._pump(upstream_reader, client_writer)
            )
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            for writer in (upstream_writer, client_writer):
                if writer is not None:
                    writer.close()
            self._active -= 1

    async def close(self) -> None:
        """Stop accepting and close open connections (waits at most 5 seconds)."""
        if self._server is None:
            return
        self._server.close()
        if hasattr(self._server, "close_clients"):  # Python >= 3.13
            self._server.close_clients()
        try:
            await asyncio.wait_for(self._server.wait_closed(), timeout=5)
        except asyncio.TimeoutError:
            pass
        self._server = None


class SingularityEnvironment(BaseEnvironment):
    """
    Singularity-based environment for HPC clusters.

    This environment:
    1. Pulls Docker images and converts them to .sif format
    2. Runs a FastAPI server inside the container for command execution
    3. Uses bind mounts for file transfer

    Optional kwargs (via harbor_environment_kwargs):
        singularity_image_cache_dir: Path to cache .sif files
        singularity_no_mount: Comma-separated mount types to suppress
            (default "home,tmp,bind-paths"). Use "" to allow all Singularity mounts.
        singularity_fakeroot: Whether to pass --fakeroot to singularity exec (default True,
            matches prior unconditional behavior). [CUSTOM] Set to False on clusters
            where unprivileged user namespaces are disabled -- --fakeroot needs them
            and fails with "Failed to create user namespace: maximum number of user
            namespaces exceeded" otherwise. Removing only this flag (keeping
            --writable-tmpfs --containall --pid) succeeds unprivileged. Losing --fakeroot
            means the container's process runs as the real host UID instead of a
            root-mapped one, so anything that writes to root-owned paths at runtime
            will fail -- see docs/infrastructure/engineering-notes/ (harbor section) for
            the concrete consequence found in a real task's tests/test.sh and the
            mitigation. [CUSTOM] The verifier hardening (_harden_verifier_tests) needs it
            False: it relies on the image's files being read-only to the agent. With
            --fakeroot the agent is root in the container and can replace the image's
            pytest or site-packages. On Leonardo (CINECA), SingularityPRO's --fakeroot
            fails (user namespaces are disabled); Apptainer's works on compute nodes but,
            with no /etc/subuid entries, maps a single uid and emulates every other one
            with libfakeroot: a process "switched" to another uid is still root to the
            kernel, so agent and verifier cannot run as different users either.
        singularity_scratch_dir: [CUSTOM] Host directory under which each container gets
            its own fresh scratch directory (default: the system temp dir, i.e. $TMPDIR or
            /tmp). The container's /tmp and $HOME live there instead of in the
            --writable-tmpfs overlay, which is capped at 64 MiB ("sessiondir max size") and
            was filled by the verifier's `pip install` of test dependencies (ENOSPC). The
            directory is new for every container and removed in stop(), so nothing is
            shared between trials, and the host $HOME is never touched. Created if missing.
            Best per job (e.g. $SLURM_JOB_ID): a killed job never runs stop(), and its
            directories can then be removed by job id.
        singularity_scratch_workdir: [CUSTOM] Put the workdir on that scratch directory too
            (default False). The bootstrap copies the task's files into the workdir, and the
            agent writes its outputs there: large files fill the overlay (ENOSPC). Only for
            images that ship nothing in the workdir (true of the harbor category images,
            whose /app is empty): --scratch hides what the image has there, so start() fails
            if the image has anything there (_inspect_image).
            Ignored when the workdir is / or already lies under /tmp or $HOME.
        singularity_network_isolation: [CUSTOM] Run every container in its own network
            namespace with only loopback (default True; see _start_isolated_server). The
            ports a task opens no longer collide between trials, the exec server is not
            reachable from other containers, and the only way out is the proxy. False keeps
            the shared host network and the TCP exec server. Either way the container's
            hostname is _CONTAINER_HOSTNAME, not the node's (see _identity_args).
        singularity_socket_dir: [CUSTOM] Host directory for the per-container unix sockets of
            network isolation (default /tmp). Socket paths are limited to ~107 bytes, so it
            must be short: not $TMPDIR, which may point to a long Lustre path.
        workdir: Container working directory override.
    """

    def __init__(
        self,
        environment_dir: Path,
        environment_name: str,
        session_id: str,
        trial_paths: TrialPaths,
        task_env_config: EnvironmentConfig,
        singularity_image_cache_dir: Path | str | None = None,
        singularity_force_pull: bool = False,
        singularity_no_mount: str | None = None,
        singularity_fakeroot: bool = True,
        singularity_scratch_dir: Path | str | None = None,
        singularity_scratch_workdir: bool = False,
        singularity_network_isolation: bool = True,
        singularity_socket_dir: Path | str = "/tmp",
        workdir: str | None = None,
        *args,
        **kwargs,
    ):
        self._fakeroot = singularity_fakeroot
        # Set before super().__init__(): the base class checks can_disable_internet there.
        self._network_isolation = singularity_network_isolation
        self._socket_base = str(singularity_socket_dir)
        self._scratch_base = str(singularity_scratch_dir) if singularity_scratch_dir else None
        self._scratch_workdir = singularity_scratch_workdir
        if singularity_image_cache_dir:
            self._image_cache_dir = Path(singularity_image_cache_dir)
        else:
            self._image_cache_dir = Path(tempfile.mkdtemp(prefix="singularity_cache_"))

        self._force_pull = singularity_force_pull
        self._singularity_no_mount = singularity_no_mount
        self._workdir_override = workdir

        super().__init__(
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            *args,
            **kwargs,
        )

        self._server_process: asyncio.subprocess.Process | None = None
        self._server_port: int | None = None
        self._staging_dir: Path | None = None
        self._scratch_dir: Path | None = None
        # [CUSTOM] Host directory of the generated /etc files (see _identity_args), and the
        # image's own accounts to keep in them (see _inspect_image).
        self._identity_dir: Path | None = None
        self._image_passwd = ""
        self._image_group = ""
        self._sif_path: Path | None = None
        self._stream_task: asyncio.Task | None = None
        self._memory_watchdog_task: asyncio.Task | None = None
        self._http_client: httpx.AsyncClient | None = None
        # [CUSTOM] Network isolation: per-container directory of the exec and proxy sockets,
        # and the host side of the proxy path.
        self._run_dir: Path | None = None
        self._proxy_forwarder: _ProxyForwarder | None = None

        self._memory_limit_bytes = self.task_env_config.memory_mb * 1024 * 1024
        self._memory_limit_exceeded: str | None = None
        # [CUSTOM] Processes that existed when the server became ready (Singularity runtime
        # parent, sinit, bootstrap/_hbexec server, anything setup.sh left running). The
        # memory watchdog never picks them as OOM victims.
        self._protected_pids: set[int] = set()
        # [CUSTOM] Processes the memory watchdog killed (pid, cmdline, MB), for logs/metrics.
        self._memory_kills: list[tuple[int, str, int]] = []

        self._workdir = self._resolve_workdir()

    @staticmethod
    def type() -> EnvironmentType:
        return EnvironmentType.SINGULARITY

    @property
    def is_mounted(self) -> bool:
        return True

    @property
    def supports_gpus(self) -> bool:
        return False

    @property
    def can_disable_internet(self) -> bool:
        # [CUSTOM] With network isolation, allow_internet=false just leaves the proxy out.
        return self._network_isolation

    @property
    def _is_sif_image(self) -> bool:
        """True when docker_image points to a pre-built .sif file."""
        return bool(self.task_env_config.docker_image and self.task_env_config.docker_image.endswith(".sif"))

    @property
    def _dockerfile_path(self) -> Path:
        return self.environment_dir / "Dockerfile"

    def _validate_definition(self):
        """Validate that required files and configuration exist."""
        if not self.task_env_config.docker_image:
            raise ValueError(
                "Singularity environment requires 'docker_image' in task.toml [environment]. "
                "Set it to a Docker image name (e.g. 'ubuntu:22.04') or a .sif file path."
            )

        if self._is_sif_image:
            sif_path = Path(self.task_env_config.docker_image)
            if not sif_path.exists():
                raise FileNotFoundError(
                    f".sif file not found: {sif_path}. Please convert Docker images to .sif format first."
                )
            self.logger.debug(f"Using pre-built .sif image: {sif_path}")

    def _resolve_workdir(self) -> str:
        """Resolve container workdir: kwarg > Dockerfile WORKDIR > default.

        [CUSTOM] Always absolute and normalized, as it goes to --pwd, --scratch and the
        bootstrap (see _resolve_dockerfile_workdir). A WORKDIR with a variable falls back to /app.
        """
        if self._workdir_override and self._workdir_override.strip():
            return posixpath.normpath(posixpath.join("/", self._workdir_override.strip()))
        if self._dockerfile_path.exists():
            try:
                return _resolve_dockerfile_workdir(self._dockerfile_path) or "/app"
            except ValueError as e:
                self.logger.warning(f"{self._dockerfile_path}: {e}; using /app")
            except Exception:
                pass
        return "/app"

    def _reserve_port(self) -> tuple[socket.socket, int]:
        """Reserve a free port by keeping the socket bound.

        Returns a tuple of (socket, port). The caller must close the socket
        when ready to use the port, minimizing the race condition window.

        Uses SO_REUSEADDR so the port can be immediately reused after closing.
        """
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))  # Bind to loopback, random port
        s.listen(1)
        port = s.getsockname()[1]
        return s, port

    async def _convert_docker_to_sif(self, docker_image: str) -> Path:
        """Convert a Docker image to Singularity .sif format.

        Uses file locking to prevent race conditions when multiple concurrent
        tasks try to convert the same image simultaneously.
        """
        # Create safe filename
        safe_name = docker_image.replace("/", "_").replace(":", "_")
        sif_path = self._image_cache_dir / f"{safe_name}.sif"
        lock_path = self._image_cache_dir / f"{safe_name}.sif.lock"

        # Create cache directory if needed
        self._image_cache_dir.mkdir(parents=True, exist_ok=True)

        # Quick check before acquiring lock (optimization for cached images)
        if not self._force_pull and sif_path.exists():
            self.logger.debug(f"Using cached Singularity image: {sif_path}")
            return sif_path

        # Acquire file lock to prevent concurrent conversions
        self.logger.debug(f"Acquiring lock for image conversion: {docker_image}")
        lock_file = open(lock_path, "w")
        try:
            # Run blocking flock in thread executor to avoid blocking event loop
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX))
            self.logger.debug(f"Lock acquired for: {docker_image}")

            # Handle force pull - delete existing .sif if requested
            if self._force_pull and sif_path.exists():
                self.logger.debug(f"Force pull enabled, removing cached image: {sif_path}")
                sif_path.unlink()

            # Double-check after acquiring lock (another process may have created it)
            if sif_path.exists():
                self.logger.debug(f"Using cached Singularity image (created by another process): {sif_path}")
                return sif_path

            self.logger.info(f"Converting Docker image to Singularity: {docker_image}")

            # Ensure image has a tag
            if ":" not in docker_image:
                docker_image = f"{docker_image}:latest"

            # Use a temporary file for pulling, then rename atomically
            tmp_sif_path = self._image_cache_dir / f"{safe_name}.sif.tmp.{self.session_id}"

            # Pull from Docker registry
            cmd = ["singularity", "pull", str(tmp_sif_path), f"docker://{docker_image}"]

            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await process.communicate()

            if process.returncode != 0:
                # Clean up failed temporary file
                if tmp_sif_path.exists():
                    tmp_sif_path.unlink()
                error_msg = stderr.decode(errors="replace")
                raise RuntimeError(f"Failed to convert Docker image: {error_msg}")

            # Atomically rename temp file to final path
            tmp_sif_path.rename(sif_path)

            self.logger.info(f"Created Singularity image: {sif_path}")
            return sif_path
        finally:
            # Release the lock
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()

    async def _start_server(self) -> None:
        """Start the FastAPI server inside the Singularity container.

        [CUSTOM] With network isolation (the default) see _start_isolated_server. Otherwise
        the server listens on a TCP port of the shared host network, with port reservation
        and retry logic to handle race conditions where another process might grab the port
        between reservation and binding.
        """
        # Create staging directory for file transfers (done once, outside retry loop)
        self._staging_dir = Path(tempfile.mkdtemp(prefix="singularity_staging_"))
        self._staging_dir.chmod(0o755)

        # Copy server.py to staging with a non-obvious name to avoid being killed
        server_script = Path(__file__).parent / "server.py"
        staging_server = self._staging_dir / "_hbexec.py"
        shutil.copy(server_script, staging_server)
        # [CUSTOM] Imported by the server (--proxy-forward) and run by bootstrap during setup.sh.
        shutil.copy(Path(__file__).parent / "proxy_forwarder.py", self._staging_dir / "proxy_forwarder.py")
        # [CUSTOM] Shell startup files with a fixed prompt, copied into $HOME by bootstrap.
        (self._staging_dir / "bashrc").write_text(_shell_rc(self._fakeroot))
        (self._staging_dir / "bash_profile").write_text(_SHELL_PROFILE)
        # [CUSTOM] Bound over /etc/hosts, and without --fakeroot over /etc/passwd and /etc/group,
        # from a directory the container does not mount (see _identity_args).
        self._identity_dir = Path(tempfile.mkdtemp(prefix="singularity_identity_"))
        (self._identity_dir / "hosts").write_text(_hosts_file(_CONTAINER_HOSTNAME))
        if not self._fakeroot:
            passwd = _passwd_file(os.getuid(), os.getgid(), self._image_passwd)
            (self._identity_dir / "passwd").write_text(passwd)
            (self._identity_dir / "group").write_text(_group_file(os.getgid(), os.getgroups(), self._image_group))
        # [CUSTOM] Without --fakeroot Singularity sets $HOME to the host home path: the bootstrap
        # sets HOME, USER and LOGNAME to match _passwd_file.
        identity_env = (
            ""
            if self._fakeroot
            else f'export HOME="{_CONTAINER_HOME}" USER="{_CONTAINER_USER}" LOGNAME="{_CONTAINER_USER}"\n'
        )

        # Create bootstrap script: run task setup once, then start server.
        # Server is invoked as "_hbexec.py" (non-obvious name so agent kill commands
        # like "pkill -f server.py" don't match). Python is resolved inside bootstrap
        # (venv/conda/system) and exec'd so the process can have a different name.
        bootstrap_script = self._staging_dir / "bootstrap.sh"
        bootstrap_script.write_text(
            "#!/bin/bash\n"
            "# Harbor server bootstrap - minimal plumbing then start server.\n"
            "# First arg is WORKDIR (container cwd), rest are server args.\n"
            'export WORKDIR="${1:-/app}"; shift\n'
            'export HARBOR_STAGING="/staging/env_files"\n'
            "# [CUSTOM] No host paths in the environment, and no Singularity prompt overriding\n"
            "# ~/.bashrc's: see _HOST_PATH_ENV_VARS and _PROMPT_ENV_VARS.\n"
            f"unset {' '.join(_HOST_PATH_ENV_VARS + _PROMPT_ENV_VARS)}\n"
            f"{identity_env}"
            "\n"
            'mkdir -p "$WORKDIR"\n'
            "# [CUSTOM] tmux socket dir in /, outside the workdir: tests check what the agent left\n"
            "# in /app (e.g. no directories but output/), and some tasks ask it to clean up /tmp.\n"
            'export TMUX_TMPDIR="/.tmux-sockets"\n'
            'mkdir -p "$TMUX_TMPDIR"\n'
            "# [CUSTOM] The tasks' tests were written for pandas 2, where text columns are `object`. The\n"
            "# images have pandas 3, where they are `str`, so `assert df[c].dtype == object` fails on a\n"
            "# correct answer. This pandas 3 option restores the old type, for the agent and the tests.\n"
            'export PANDAS_FUTURE_INFER_STRING="0"\n'
            "# [CUSTOM] The images have python3 but no `python`, which some tests run. A link last in\n"
            "# PATH, so that a `python` the agent installs (e.g. in a venv) comes first.\n"
            "if ! command -v python >/dev/null && command -v python3 >/dev/null; then\n"
            '    mkdir -p /.harbor-bin && ln -sf "$(command -v python3)" /.harbor-bin/python\n'
            '    export PATH="$PATH:/.harbor-bin"\n'
            "fi\n"
            "\n"
            "# [CUSTOM] Fixed shell prompt (user@sandbox) instead of the host user and node: see\n"
            "# _shell_rc. $HOME is the container's fresh scratch, so nothing of the host is touched.\n"
            'if [ -n "${HOME:-}" ] && [ -d "$HOME" ]; then\n'
            '    cp /staging/bashrc "$HOME/.bashrc"\n'
            '    cp /staging/bash_profile "$HOME/.bash_profile"\n'
            "fi\n"
            "\n"
            "# [CUSTOM] Deliver the task's environment files into the workdir, as the Dockerfile's\n"
            "# `COPY files/ /app/` would: the shared category images do not bake them in.\n"
            "# The copy lives in the container's writable tmpfs (or its scratch directory, with\n"
            "# singularity_scratch_workdir), so the model works on its own copy and never edits\n"
            "# the task store bind-mounted at $HARBOR_STAGING.\n"
            "# Entry by entry: `cp -a src/. dst/` would also try to set the workdir's own\n"
            "# timestamps, which fails on a root-owned image dir.\n"
            'if [ -d "$HARBOR_STAGING" ]; then\n'
            '    find "$HARBOR_STAGING" -mindepth 1 -maxdepth 1 -exec cp -a {} "$WORKDIR"/ \\;\n'
            "fi\n"
            "\n"
            "# [CUSTOM] Network isolation (singularity_network_isolation). HARBOR_EXEC_FD is the exec\n"
            "# server's listening socket, inherited from the host: it is closed for everything started\n"
            "# here (setup.sh and whatever it leaves running), so that only the server holds it.\n"
            "# HARBOR_PROXY_FORWARD=<port>:<unix socket> runs a temporary proxy forwarder while\n"
            "# setup.sh runs (it may install packages); afterwards the server relays the proxy itself.\n"
            'EXEC_FD="${HARBOR_EXEC_FD:-}"\n'
            'PROXY_FORWARD="${HARBOR_PROXY_FORWARD:-}"\n'
            "unset HARBOR_EXEC_FD HARBOR_PROXY_FORWARD\n"
            "\n"
            "# Run task-specific setup from staging (the files above are already in the workdir)\n"
            'if [ -f "$HARBOR_STAGING/setup.sh" ]; then\n'
            '    FWD_PID=""\n'
            '    if [ -n "$PROXY_FORWARD" ]; then\n'
            '        FWD_PORT="${PROXY_FORWARD%%:*}"\n'
            '        python3 /staging/proxy_forwarder.py "$FWD_PORT" "${PROXY_FORWARD#*:}" {EXEC_FD}<&- &\n'
            "        FWD_PID=$!\n"
            "        for _ in $(seq 50); do\n"
            '            (exec 3<>"/dev/tcp/127.0.0.1/$FWD_PORT") 2>/dev/null && break\n'
            "            sleep 0.1\n"
            "        done\n"
            "    fi\n"
            '    echo "[harbor] Running task setup.sh..." >&2\n'
            '    if [ -n "$EXEC_FD" ]; then\n'
            '        bash "$HARBOR_STAGING/setup.sh" {EXEC_FD}<&-\n'
            "    else\n"
            '        bash "$HARBOR_STAGING/setup.sh"\n'
            "    fi\n"
            '    if [ -n "$FWD_PID" ]; then\n'
            '        kill "$FWD_PID" 2>/dev/null; wait "$FWD_PID" 2>/dev/null\n'
            "    fi\n"
            "fi\n"
            "\n"
            "# Find a Python with uvicorn available\n"
            'PYTHON_EXEC=""\n'
            'for cand in "$(command -v python3 2>/dev/null)" "${WORKDIR}/.venv/bin/python3" "/usr/bin/python3" "/opt/conda/bin/python3" "/opt/miniconda3/bin/python3"; do\n'
            '  if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c "import uvicorn" 2>/dev/null; then\n'
            '    PYTHON_EXEC="$cand"; break\n'
            "  fi\n"
            "done\n"
            'if [ -z "$PYTHON_EXEC" ]; then\n'
            '  echo "[harbor] Error: no python3 with uvicorn found. Install in Dockerfile or setup.sh" >&2\n'
            "  exit 1\n"
            "fi\n"
            "# Resolve to absolute path so Python finds venv site-packages\n"
            'if [ "${PYTHON_EXEC#/}" = "$PYTHON_EXEC" ]; then\n'
            '  PYTHON_EXEC="$(cd "$(dirname "$PYTHON_EXEC")" && pwd)/$(basename "$PYTHON_EXEC")"\n'
            "fi\n"
            'exec "$PYTHON_EXEC" "$@"\n'
        )
        bootstrap_script.chmod(0o755)

        if self._network_isolation:
            await self._start_isolated_server()
            return

        # Try to start server with retry logic for port conflicts
        max_port_retries = 3
        last_error = None

        for port_attempt in range(max_port_retries):
            # [CUSTOM] Every attempt gets a fresh scratch (see _new_scratch_dir).
            await self._new_scratch_dir()
            # Reserve a port - keeps socket bound to minimize race window
            reserved_socket, port = self._reserve_port()
            self._server_port = port

            cmd = [
                "singularity",
                "exec",
                *self._singularity_exec_args(),
                str(self._sif_path),
                *self._bootstrap_cmd(["--port", str(self._server_port)]),
            ]

            self.logger.info(
                f"Starting Singularity container with server on port {self._server_port} (attempt {port_attempt + 1}/{max_port_retries})"
            )

            # Release the reserved port and immediately start the container
            # The small window here is unavoidable, but SO_REUSEADDR helps
            reserved_socket.close()

            # [CUSTOM] New session: the container must not share the host process group. Otherwise
            # task code calling killpg() on its own group (e.g. a test script whose child
            # was started without setsid) SIGKILLs ng_run and every Gym server with it.
            self._server_process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )

            # Start background task to stream server output
            self._stream_task = asyncio.create_task(self._stream_server_output())

            # Wait for server to be ready
            self._http_client = httpx.AsyncClient(base_url=f"http://localhost:{self._server_port}", timeout=30.0)
            server_ready = False

            for i in range(60):  # 60 second timeout for server startup
                try:
                    response = await self._http_client.get("/health")
                    if response.status_code == 200:
                        # IMPORTANT: Verify OUR server is still alive before declaring ready.
                        # Another concurrent trial may have grabbed this port and responded
                        # to our health check (Singularity shares host network namespace).
                        if self._server_process.returncode is not None:
                            await self._stream_task
                            last_error = RuntimeError(
                                f"Port collision on {self._server_port}: health check succeeded "
                                f"but our server process died. Another trial grabbed this port."
                            )
                            self.logger.warning(
                                f"Health check succeeded but server process died - "
                                f"port {self._server_port} collision with another trial"
                            )
                            break  # Will trigger retry with new port
                        self._on_server_ready()
                        server_ready = True
                        break
                except httpx.RequestError:
                    pass

                # Check if process died (possibly due to port conflict)
                if self._server_process.returncode is not None:
                    await self._stream_task
                    last_error = RuntimeError(
                        f"Server process died on port {self._server_port}. Check trial.log for server output."
                    )
                    self.logger.warning(
                        f"Server failed to start on port {self._server_port}, will retry with new port"
                    )
                    break

                await asyncio.sleep(1)

            if server_ready:
                return

            # Clean up failed attempt before retry
            if self._http_client:
                await self._http_client.aclose()
                self._http_client = None

        # All retries exhausted
        raise last_error or RuntimeError(
            f"Failed to start Singularity FastAPI server after {max_port_retries} port attempts"
        )

    async def _start_isolated_server(self) -> None:
        """[CUSTOM] Start the server in a container with its own network namespace.

        - `--net --network none`: the container has only loopback. The ports a task opens
          collide with no other trial (150 tasks use fixed ports; GRPO runs the samples of a
          task at the same time), and no other container can reach them.
        - Exec channel: the host creates the server's listening unix socket in a 0700
          directory that is not mounted in the container, and passes it as an inherited fd
          (`--fd`). It is in no filesystem the agent sees: the agent cannot remove it, other
          trials cannot reach it (on the shared network they could POST /exec to any trial's
          127.0.0.1 port), and only this user's host processes can connect. pass_fds makes
          the fd inheritable in this child only; bootstrap.sh closes it for setup.sh.
        - Proxy: _ProxyForwarder relays a unix socket, bound read-only at
          _CONTAINER_NET_DIR, to the real proxy; the server relays
          127.0.0.1:_PROXY_FORWARDER_PORT to it, and the container's proxy variables point
          there. Without a proxy, or with allow_internet=false, there is no way out at all.
        - /etc/hosts is generated (_hosts_file, bound by _identity_args on both paths):
          `localhost` used to be resolved by the cluster DNS, which the container cannot
          reach any more.

        Raises:
            ValueError: if the exec socket path would be too long (singularity_socket_dir),
                or the proxy variables are inconsistent (see _host_proxy).
            RuntimeError: if the server dies or is not ready within 60 seconds.
        """
        self._run_dir = Path(tempfile.mkdtemp(prefix="hb-", dir=self._socket_base))  # mode 0700
        exec_socket = self._run_dir / "exec.sock"
        if len(str(exec_socket)) > _MAX_UNIX_SOCKET_PATH:
            raise ValueError(
                f"Unix socket path {exec_socket} is longer than {_MAX_UNIX_SOCKET_PATH} bytes: "
                "set singularity_socket_dir to a shorter directory"
            )
        binds: list[str] = []

        # The container gets the forwarder's address instead of the real proxy's.
        env = {
            k: v
            for k, v in os.environ.items()
            if not (k.startswith("SINGULARITYENV_") and k.removeprefix("SINGULARITYENV_") in _PROXY_ENV_VARS)
        }
        server_args: list[str] = []
        proxy = _host_proxy(os.environ) if self.task_env_config.allow_internet else None
        if proxy is not None:
            net_dir = self._run_dir / "net"
            net_dir.mkdir(mode=0o755)
            self._proxy_forwarder = _ProxyForwarder(net_dir / "proxy.sock", proxy.hostname, proxy.port)
            await self._proxy_forwarder.start()
            binds += ["-B", f"{net_dir}:{_CONTAINER_NET_DIR}:ro"]
            env.update(_isolated_proxy_env(proxy))
            proxy_forward = f"{_PROXY_FORWARDER_PORT}:{_CONTAINER_NET_DIR}/proxy.sock"
            env["SINGULARITYENV_HARBOR_PROXY_FORWARD"] = proxy_forward
            server_args += ["--proxy-forward", proxy_forward]
        elif self.task_env_config.allow_internet:
            self.logger.warning("No proxy in SINGULARITYENV_HTTP(S)_PROXY: the container has no internet access")

        await self._new_scratch_dir()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(exec_socket))
            listener.listen(128)
            fd = listener.fileno()
            env["SINGULARITYENV_HARBOR_EXEC_FD"] = str(fd)
            cmd = [
                "singularity",
                "exec",
                *self._singularity_exec_args(),
                "--net",
                "--network",
                "none",
                *binds,
                str(self._sif_path),
                *self._bootstrap_cmd(["--fd", str(fd), *server_args]),
            ]
            self.logger.info("Starting network-isolated Singularity container")
            # New session: see _start_server.
            self._server_process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(fd,),
                env=env,
            )
        finally:
            # The container holds the socket from here on: when it exits, connecting fails at once.
            listener.close()

        self._stream_task = asyncio.create_task(self._stream_server_output())
        self._http_client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=str(exec_socket)), base_url="http://harbor", timeout=30.0
        )
        # The socket accepts connections before the server runs (setup.sh comes first): a
        # health check waits in the backlog until the server serves it, or times out.
        deadline = asyncio.get_running_loop().time() + 60
        while asyncio.get_running_loop().time() < deadline:
            try:
                if (await self._http_client.get("/health", timeout=5.0)).status_code == 200:
                    self._on_server_ready()
                    return
            except httpx.RequestError:
                pass
            if self._server_process.returncode is not None:
                await self._stream_task
                raise RuntimeError("Server process died before becoming ready. Check trial.log for server output.")
            await asyncio.sleep(0.5)
        raise RuntimeError("Singularity FastAPI server not ready after 60 seconds")

    def _on_server_ready(self) -> None:
        """Log readiness and start the memory watchdog, protecting the processes running now."""
        self.logger.info("Singularity FastAPI server is ready")
        # Start memory watchdog now that server is ready
        self._protected_pids = _process_tree(self._server_process.pid)
        self._memory_watchdog_task = asyncio.create_task(self._memory_watchdog())

    def _singularity_exec_args(self) -> list[str]:
        """Options of `singularity exec` common to both server modes.

        [CUSTOM] Uses the scratch directory _new_scratch_dir made for this attempt.

        Note: --memory and --cpus flags are NOT used because they require cgroups support
        (systemd running as init), which is typically not available on HPC clusters.
        Resource limits should be enforced at the SLURM level instead (via --mem,
        --cpus-per-task in sbatch/srun).

        Returns:
            The options between `singularity exec` and the image: mounts, --writable-tmpfs,
            --containall, --pid, scratch directories and bind mounts.
        """
        # Mount task environment/files so setup.sh can run before server (e.g. install Python/uvicorn)
        env_files_dir = self.environment_dir / "files"
        bind_mounts = [
            "-B",
            f"{self._staging_dir}:/staging",
            "-B",
            f"{self.trial_paths.verifier_dir}:{EnvironmentPaths.verifier_dir}",
            "-B",
            f"{self.trial_paths.agent_dir}:{EnvironmentPaths.agent_dir}",
        ]
        if env_files_dir.exists():
            bind_mounts.extend(["-B", f"{env_files_dir}:/staging/env_files:ro"])
        # --no-mount: default home,tmp,bind-paths so host $HOME is not mounted
        # (avoid altering host .bashrc/.bash_profile). Override via
        # harbor_environment_kwargs singularity_no_mount (use "" to allow all mounts).
        no_mount_args: list[str] = []
        singularity_no_mount = self._singularity_no_mount
        if singularity_no_mount is None:
            singularity_no_mount = "home,tmp,bind-paths"
        if singularity_no_mount:
            for part in singularity_no_mount.split(","):
                part = part.strip()
                if part:
                    no_mount_args.extend(["--no-mount", part])
        # [CUSTOM] /tmp and $HOME on this attempt's host-side scratch (_new_scratch_dir). Inside
        # the container $HOME is _container_home (see _identity_args); --scratch puts an empty
        # directory over that path, the host home is never mounted.
        assert self._scratch_dir is not None, "call _new_scratch_dir first"
        scratch_args = ["-W", str(self._scratch_dir), "--scratch", "/tmp", "--scratch", self._container_home]
        # [CUSTOM] singularity_scratch_workdir: the workdir out of the 64 MiB overlay as well.
        if self._workdir_on_scratch:
            scratch_args += ["--scratch", self._workdir]
        # [CUSTOM] Under --fakeroot the agent is root with every capability in its namespace:
        # with CAP_SYS_ADMIN it could remount the read-only binds writable (the task store at
        # /staging/env_files, shared by every rollout) or unmount /etc/hosts. Dropping it keeps
        # what tasks need as root (useradd, chown, su, writing under /usr).
        fakeroot_args = ["--fakeroot", "--drop-caps", "CAP_SYS_ADMIN"] if self._fakeroot else []
        return [
            *no_mount_args,
            "--pwd",
            self._workdir,
            "--writable-tmpfs",
            *fakeroot_args,
            "--containall",
            "--pid",
            *scratch_args,
            *bind_mounts,
            *_identity_args(self._identity_dir, self._fakeroot),
        ]

    def _bootstrap_cmd(self, server_args: list[str]) -> list[str]:
        """Build the container command: bootstrap.sh, then the server.

        Args:
            server_args: How the server listens (`--port N` or `--fd N`, plus
                `--proxy-forward`); `--workdir` is added here.

        Returns:
            The command and its arguments, to follow the image path.
        """
        # Use exec + wrapper so /app exists before runtime chdir to image WORKDIR (R2E-Gym has no /app)
        return [
            "bash",
            "-c",
            'exec /staging/bootstrap.sh "$@"',
            "bash",
            self._workdir,
            "/staging/_hbexec.py",
            *server_args,
            "--workdir",
            self._workdir,
        ]

    @property
    def _container_home(self) -> str:
        """[CUSTOM] $HOME in the container (_container_identity)."""
        return _container_identity(self._fakeroot)[1]

    @property
    def _workdir_on_scratch(self) -> bool:
        """[CUSTOM] Whether the workdir gets its own --scratch (singularity_scratch_workdir).

        Not for / , nor for a workdir already under /tmp or $HOME, which are on the scratch.
        """
        workdir = Path(self._workdir)
        if not self._scratch_workdir or workdir == Path("/"):
            return False
        return not any(workdir.is_relative_to(p) for p in (Path("/tmp"), Path(self._container_home)))

    async def _inspect_image(self) -> None:
        """[CUSTOM] Read from the image what the container needs before it starts.

        - Without --fakeroot, its /etc/passwd and /etc/group, whose accounts the generated ones
          keep (_passwd_file, _group_file): `id www-data` works as in the image.
        - With the workdir on its own --scratch, whether the image has files there: --scratch
          would hide them (e.g. a ${WORKDIR}/.venv the bootstrap looks for uvicorn in). The
          harbor category images have an empty /app; a new image that does not would break
          quietly.

        If the probe fails, a warning is logged and the trial goes on (minimal passwd and group,
        workdir not checked).

        Raises:
            RuntimeError: if the image has an entry in a workdir that --scratch would hide.
        """
        if self._fakeroot and not self._workdir_on_scratch:
            return
        key = (str(self._sif_path), self._workdir)
        if key not in _IMAGE_PROBE_CACHE:
            try:
                _IMAGE_PROBE_CACHE[key] = await self._probe_image()
            except Exception as e:
                self.logger.warning(f"Could not read the accounts and workdir of {self._sif_path}: {e}")
                return
        self._image_passwd, self._image_group, entry = _IMAGE_PROBE_CACHE[key]
        if self._workdir_on_scratch and entry:
            raise RuntimeError(
                f"{self._sif_path} has files in its workdir ({entry}), which singularity_scratch_workdir "
                "would hide: turn it off for this image"
            )

    async def _probe_image(self) -> tuple[str, str, str]:
        """[CUSTOM] One `singularity exec` reading the image, for _inspect_image.

        The files are as Singularity shows them, with the host user's entries added. find
        stops at the first entry; a missing workdir (the bootstrap creates it) is empty.

        Returns:
            (/etc/passwd, /etc/group, first entry of the workdir or "").

        Raises:
            RuntimeError: if singularity fails.
        """
        script = (
            'cat /etc/passwd 2>/dev/null; echo "$1"; cat /etc/group 2>/dev/null; echo "$1"; '
            'find "$0" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null; true'
        )
        cmd = ["singularity", "exec", "--containall", "--no-mount", "home,tmp,bind-paths", str(self._sif_path)]
        process = await asyncio.create_subprocess_exec(
            *cmd,
            "sh",
            "-c",
            script,
            self._workdir,
            _PROBE_SEPARATOR,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=120)
        finally:
            if process.returncode is None:
                process.kill()
        parts = stdout.decode(errors="replace").split(f"{_PROBE_SEPARATOR}\n")
        if process.returncode != 0 or len(parts) != 3:
            raise RuntimeError(stderr.decode(errors="replace").strip() or f"exit code {process.returncode}")
        return parts[0], parts[1], parts[2].strip()

    async def _new_scratch_dir(self) -> None:
        """[CUSTOM] Replace the scratch directory with a new, empty one under singularity_scratch_dir.

        Called before every start attempt, so a retry never sees what a failed attempt wrote.
        The old one is removed in a thread: with the workdir on it, it can hold many files
        (pip installs, venvs), and removing them inline would block the event loop for all
        trials. The base directory is created if missing.
        """
        await asyncio.to_thread(self._remove_scratch_dir)
        if self._scratch_base:
            Path(self._scratch_base).mkdir(parents=True, exist_ok=True)
        self._scratch_dir = Path(tempfile.mkdtemp(prefix="singularity_scratch_", dir=self._scratch_base))

    def _remove_scratch_dir(self) -> None:
        """[CUSTOM] Delete this container's scratch directory (its /tmp, $HOME and maybe workdir)."""
        if self._scratch_dir is not None:
            _rmtree_writable(self._scratch_dir)
            self._scratch_dir = None

    async def _stream_server_output(self) -> None:
        """Stream server stdout/stderr to logger in real-time."""
        if not self._server_process or not self._server_process.stdout:
            return

        try:
            async for line in self._server_process.stdout:
                decoded = line.decode(errors="replace").rstrip()
                if decoded:
                    # Log at debug level to avoid cluttering trial logs
                    self.logger.debug(f"[server] {decoded}")
        except Exception as e:
            self.logger.debug(f"Server output stream ended: {e}")

    def _get_process_tree_memory(self, pid: int) -> int:
        """Total PSS (RSS fallback) of a process and all its descendants, in bytes; 0 on error."""
        try:
            return sum(_process_memory(p) for p in _process_tree(pid))
        except Exception:
            return 0

    def _kill_largest_processes(self, excess_bytes: int) -> tuple[list[tuple[int, str, int]], int]:
        """[CUSTOM] OOM-killer semantics: SIGKILL the largest unprotected processes until excess_bytes are freed.

        Mirrors what the kernel does in a Docker cgroup at the task's memory limit (harbor's
        Docker environment sets deploy.resources.limits.memory): processes die largest first,
        the container, the exec server and the agent's tmux session survive, and the agent
        sees "Killed" in its terminal instead of losing the whole trial.

        Returns:
            (pid, cmdline, MB) of each killed process, and the bytes they held.
        """
        candidates = sorted(
            ((_process_memory(p), p) for p in _process_tree(self._server_process.pid) - self._protected_pids),
            reverse=True,
        )
        killed, freed = [], 0
        for mem, pid in candidates:
            if freed >= excess_bytes or mem == 0:
                break
            cmdline = _process_cmdline(pid)
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                continue
            killed.append((pid, cmdline, mem // 1024 // 1024))
            freed += mem
        return killed, freed

    async def _memory_watchdog(self) -> None:
        """Monitor memory usage and enforce the task's memory limit.

        This runs as a background task while the container is active.
        Features:
        - Checks every 1s ([CUSTOM] was 3s below 50% usage)
        - Explosion detection: warns if memory growth rate would hit limit in <5s
        - Kill threshold at 95%: leaves headroom before actual OOM
        - [CUSTOM] Over the threshold, kills the largest unprotected processes (see
          _kill_largest_processes), as the kernel OOM killer does in harbor's Docker
          environment; kills the whole container only when that cannot bring usage under
          the threshold, or after max_kill_rounds rounds in one trial
        """
        # Configuration
        base_interval = 1  # seconds - normal check interval ([CUSTOM] was 3: a fast hog overshot the limit 3x)
        fast_interval = 1  # seconds - when memory is high
        warning_threshold = 0.5  # Switch to fast mode at 50%
        kill_threshold = 0.95  # Kill at 95% to leave headroom
        max_kill_rounds = 50  # process-kill rounds per trial before killing the container

        # State tracking
        last_mem_usage = 0
        last_check_time = 0.0
        kill_rounds = 0

        self.logger.debug(
            f"Memory watchdog started: limit={self._memory_limit_bytes // 1024 // 1024}MB, "
            f"kill_at={kill_threshold * 100:.0f}%, intervals={fast_interval}s/{base_interval}s"
        )

        while True:
            try:
                # Check if server is still running
                if not self._server_process or self._server_process.returncode is not None:
                    self.logger.debug("Memory watchdog: server process ended, stopping watchdog")
                    break

                # Get memory usage of the entire process tree
                current_time = asyncio.get_event_loop().time()
                mem_usage = self._get_process_tree_memory(self._server_process.pid)
                mem_mb = mem_usage / 1024 / 1024
                limit_mb = self._memory_limit_bytes / 1024 / 1024
                usage_pct = mem_usage / self._memory_limit_bytes if self._memory_limit_bytes > 0 else 0

                # Calculate growth rate (bytes per second)
                if last_check_time > 0 and last_mem_usage > 0:
                    time_delta = current_time - last_check_time
                    if time_delta > 0:
                        growth_rate = (mem_usage - last_mem_usage) / time_delta
                        # Warn if growth rate would hit limit in less than 5 seconds
                        if growth_rate > 0:
                            remaining_bytes = self._memory_limit_bytes * kill_threshold - mem_usage
                            time_to_limit = remaining_bytes / growth_rate if growth_rate > 0 else float("inf")
                            if time_to_limit < 5 and time_to_limit > 0:
                                self.logger.warning(
                                    f"Memory explosion detected: {mem_mb:.0f}MB, "
                                    f"growing {growth_rate / 1024 / 1024:.0f}MB/s, "
                                    f"~{time_to_limit:.1f}s until limit"
                                )

                last_mem_usage = mem_usage
                last_check_time = current_time

                # Over the threshold (95% to leave some headroom): kill the largest processes
                # until back under it, as the kernel OOM killer would. Kill the whole container
                # only when that is impossible (the protected processes alone are over the
                # limit, or nothing could be killed) or after max_kill_rounds rounds.
                threshold_bytes = self._memory_limit_bytes * kill_threshold
                if mem_usage > threshold_bytes:
                    victims, freed = [], 0
                    if kill_rounds < max_kill_rounds:
                        victims, freed = self._kill_largest_processes(int(mem_usage - threshold_bytes))
                    self._memory_kills.extend(victims)
                    if victims and mem_usage - freed <= threshold_bytes:
                        kill_rounds += 1
                        self.logger.warning(
                            f"Memory limit exceeded: {mem_mb:.0f}MB > {limit_mb * kill_threshold:.0f}MB "
                            f"({usage_pct * 100:.0f}%). Killed {len(victims)} process(es), largest first: "
                            + "; ".join(f"pid {pid} {mb}MB {cmd[:100]}" for pid, cmd, mb in victims)
                        )
                        last_mem_usage = 0  # the next reading is after the kill: no growth rate
                        await asyncio.sleep(fast_interval)
                        continue
                    error_msg = f"Container exceeded memory limit ({mem_mb:.0f}MB > {limit_mb * kill_threshold:.0f}MB)"
                    self.logger.error(
                        f"Memory limit exceeded: {mem_mb:.0f}MB > {limit_mb * kill_threshold:.0f}MB ({usage_pct * 100:.0f}%); "
                        f"killing processes cannot bring it under the limit (round {kill_rounds}, "
                        f"{len(victims)} killed). Killing container to prevent OOM."
                    )
                    # Set flag BEFORE killing so exec() can check it
                    self._memory_limit_exceeded = error_msg
                    # Kill the Singularity process - it will clean up internal processes
                    self._server_process.kill()
                    # Don't raise here - let exec() detect the error and raise properly
                    return

                # Adaptive interval: fast when memory is high
                if usage_pct > warning_threshold:
                    interval = fast_interval
                else:
                    interval = base_interval

                await asyncio.sleep(interval)

            except asyncio.CancelledError:
                self.logger.debug("Memory watchdog cancelled")
                raise
            except Exception as e:
                self.logger.debug(f"Memory watchdog error (continuing): {e}")
                await asyncio.sleep(base_interval)  # Sleep to prevent busy-loop on errors

    async def start(self, force_build: bool) -> None:
        """Start the Singularity environment."""
        if self._is_sif_image:
            self._sif_path = Path(self.task_env_config.docker_image)
        else:
            self._sif_path = await self._convert_docker_to_sif(self.task_env_config.docker_image)
        # [CUSTOM] The image's accounts, and singularity_scratch_workdir must not hide its workdir.
        await self._inspect_image()

        # Start the FastAPI server
        await self._start_server()
        await self._check_pid_namespace()

    async def _check_pid_namespace(self) -> None:
        """[CUSTOM] Fail if the container shares the host's PID namespace.

        The agent runs as the host user, so only --pid keeps its pkill or `kill -1` away from
        the vLLM, Ray and Gym processes of the node. Singularity can be configured to ignore
        --pid (`allow pid ns = no`).

        Raises:
            RuntimeError: if the namespace is the host's, or cannot be read.
        """
        namespace = ((await self.exec("readlink /proc/self/ns/pid")).stdout or "").strip()
        if not namespace.startswith("pid:[") or namespace == os.readlink("/proc/self/ns/pid"):
            raise RuntimeError(f"The container has no PID namespace of its own ({namespace or 'unreadable'})")

    async def stop(self, delete: bool) -> None:
        """Stop the Singularity environment and all child processes."""
        # Close HTTP client (don't send /shutdown - it could hit another trial's server
        # if there was a port collision; just terminate our process directly)
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

        # Cancel memory watchdog first
        if self._memory_watchdog_task and not self._memory_watchdog_task.done():
            self._memory_watchdog_task.cancel()
            try:
                await self._memory_watchdog_task
            except asyncio.CancelledError:
                pass

        # Terminate server process and its children
        # Singularity with --containall should propagate signals to internal processes
        if self._server_process and self._server_process.returncode is None:
            pid = self._server_process.pid

            # First, try graceful termination
            # Singularity should propagate SIGTERM to container processes
            self._server_process.terminate()
            self.logger.debug(f"Sent SIGTERM to Singularity process {pid}")

            # Wait for graceful shutdown
            try:
                await asyncio.wait_for(self._server_process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                # Force kill
                self.logger.debug("Graceful shutdown timed out, force killing")
                self._server_process.kill()
                await self._server_process.wait()

            # Run pkill as a backup to catch any escaped child processes
            # (e.g., processes that daemonized or detached)
            try:
                subprocess.run(["pkill", "-9", "-P", str(pid)], capture_output=True, timeout=5)
            except Exception:
                pass

        # [CUSTOM] Network isolation: stop relaying the proxy, remove the sockets.
        if self._proxy_forwarder is not None:
            await self._proxy_forwarder.close()
            self._proxy_forwarder = None
        if self._run_dir is not None:
            shutil.rmtree(self._run_dir, ignore_errors=True)
            self._run_dir = None

        # Cancel stream task if running
        if hasattr(self, "_stream_task") and self._stream_task:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass

        # Cleanup staging directory
        if self._staging_dir and self._staging_dir.exists():
            shutil.rmtree(self._staging_dir, ignore_errors=True)
        if self._identity_dir is not None:  # [CUSTOM]
            shutil.rmtree(self._identity_dir, ignore_errors=True)
            self._identity_dir = None
        # [CUSTOM] In a thread: see _new_scratch_dir.
        await asyncio.to_thread(self._remove_scratch_dir)

        # [CUSTOM] Per-trial environment metrics for harbor_agent/app.py. Written here because
        # harbor calls stop() after the verifier, so kills in both phases count, and into the
        # trial dir itself, which is not mounted in the container (the agent cannot edit it).
        try:
            (self.trial_paths.trial_dir / ENVIRONMENT_METRICS_FILENAME).write_text(
                json.dumps({"memory_process_kills": len(self._memory_kills)})
            )
        except OSError as e:
            self.logger.warning(f"Could not write {ENVIRONMENT_METRICS_FILENAME}: {e}")

        # Note: We don't delete .sif files as they can be reused
        if delete:
            self.logger.debug(f"Singularity image preserved at {self._sif_path} for reuse")

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> ExecResult:
        """Execute a command in the Singularity container via HTTP."""
        if not self._http_client:
            raise RuntimeError("Singularity environment not started")

        # Check if memory watchdog already killed the container
        if self._memory_limit_exceeded:
            raise MemoryLimitExceededError(self._memory_limit_exceeded)

        try:
            # Calculate HTTP timeout:
            # - If timeout_sec provided: add 10s buffer for HTTP overhead
            # - If timeout_sec is None: use a generous default (600s) to prevent
            #   infinite hangs when the container dies (e.g. OOM-killed).
            _DEFAULT_HTTP_TIMEOUT = 600
            http_timeout = (timeout_sec + 10) if timeout_sec else _DEFAULT_HTTP_TIMEOUT

            response = await self._http_client.post(
                "/exec",  # relative to the client's base_url (TCP port or unix socket)
                json={
                    "command": command,
                    "cwd": cwd,
                    "env": env,
                    "timeout_sec": timeout_sec,
                },
                timeout=http_timeout,
            )
            response.raise_for_status()
            result = response.json()

            exec_result = ExecResult(
                stdout=result.get("stdout"),
                stderr=result.get("stderr"),
                return_code=result.get("return_code", 1),
            )

            # Log errors so they're visible in trial logs (stderr is otherwise discarded)
            if exec_result.return_code != 0:
                error_output = exec_result.stderr or exec_result.stdout or "<no output>"
                self.logger.warning(f"Command failed (rc={exec_result.return_code}): {error_output}")

            return exec_result

        except httpx.TimeoutException:
            # Check if memory watchdog killed the container during request
            if self._memory_limit_exceeded:
                raise MemoryLimitExceededError(self._memory_limit_exceeded)
            raise asyncio.TimeoutError(
                f"HTTP request timed out after {http_timeout} seconds" if http_timeout else "HTTP request timed out"
            )
        except (httpx.ConnectError, httpx.RemoteProtocolError):
            # Check if memory watchdog killed the container
            if self._memory_limit_exceeded:
                raise MemoryLimitExceededError(self._memory_limit_exceeded)
            raise  # Re-raise original error if not memory-related

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        """Upload a file to the container via staging directory."""
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(f"Source file not found: {source}")

        # Copy to staging
        staging_file = self._staging_dir / source.name
        shutil.copy2(source, staging_file)

        # Move to target in container
        result = await self.exec(f"cp /staging/{source.name} {target_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to upload file: {error_output}")

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        """Upload a directory to the container via staging directory."""
        source = Path(source_dir)
        if not source.exists():
            raise FileNotFoundError(f"Source directory not found: {source}")

        # Copy to staging
        staging_subdir = self._staging_dir / source.name
        if staging_subdir.exists():
            shutil.rmtree(staging_subdir)
        shutil.copytree(source, staging_subdir)

        # [CUSTOM] Harbor's Verifier uploads the task tests to /tests right before running
        # tests/test.sh, in the same container the agent used: see _prepare_verifier_upload.
        if target_dir.rstrip("/") == str(EnvironmentPaths.tests_dir):
            await self._prepare_verifier_upload(staging_subdir)

        # Create target directory and copy
        await self.exec(f"mkdir -p {target_dir}")
        result = await self.exec(f"cp -r /staging/{source.name}/* {target_dir}/")
        if result.return_code != 0:
            # Try alternative approach
            result = await self.exec(f"cp -r /staging/{source.name} {target_dir}")
            if result.return_code != 0:
                error_output = result.stderr or result.stdout or "<no output>"
                raise RuntimeError(f"Failed to upload directory: {error_output}")

    async def _prepare_verifier_upload(self, staged_tests: Path) -> None:
        """[CUSTOM] Keep files the agent wrote from deciding the verifier's result.

        The agent can write anywhere the verifier later reads:
        - / is writable in the overlay: it can create /tests (e.g. a conftest.py), or a
          /pytest.ini, which pytest finds because it looks for its configuration in /tests
          and the directories above it. With one, / becomes the rootdir and a /conftest.py
          is loaded too (with pytest < 8, even without a configuration file);
        - /app is the cwd of test.sh: `python3 -m pytest` puts it first on sys.path, so an
          agent's inspect.py or pytest.py replaces the real module;
        - its $HOME is the verifier's too: test.sh pip-installs into ~/.local (the image's
          site-packages are not writable without --fakeroot), and Python puts that user site
          before the image's packages and runs its usercustomize.py and .pth files, so a fake
          pytest, a pytest plugin or startup code planted there would decide the result;
        - /logs/verifier is a host directory: a reward file left there counts if test.sh
          exits before writing its own.
        Before the tests are copied in:
        - remove /tests, which the task images do not ship (verification fails if it cannot);
        - remove reward and report files from the verifier directory;
        - replace a known test.sh with a hardened copy (_harden_verifier_tests).
        The agent's code and the packages it installed stay importable by the tests.

        A process the agent left running can still act during verification (e.g. recreate
        files after these checks): only killing the agent's processes would stop it.
        """
        # The agent runs as the same user, so it can make rm fail: with `chmod 555 /tests`, a
        # planted conftest.py stays while cp still overwrites the test files it pre-created.
        # Permissions are restored first, and a /tests that is still there aborts verification.
        tests_dir = EnvironmentPaths.tests_dir
        result = await self.exec(
            f"chmod -R u+rwX {tests_dir} 2>/dev/null; rm -rf {tests_dir} && test ! -e {tests_dir}"
        )
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Could not clear {tests_dir} before verification: {error_output}")
        for path in (
            self.trial_paths.reward_text_path,
            self.trial_paths.reward_json_path,
            self.trial_paths.verifier_dir / "ctrf.json",
        ):
            path.unlink(missing_ok=True)
        self._harden_verifier_tests(staged_tests)

    def _harden_verifier_tests(self, staged_tests: Path) -> None:
        """[CUSTOM] Replace the staged copy of a known test.sh with _HARDENED_TEST_RUNNER.

        Same steps, output and reward as the original, but:
        - pip runs with a new empty $HOME, so the agent's ~/.local and pip configuration play
          no part in installing pytest and the test requirements;
        - pytest runs under `python3 -P -s`: the cwd /app and the agent's user site are
          appended at the end of sys.path (still importable, but they cannot shadow the
          stdlib, pytest or the image's packages) and the user site's usercustomize.py and
          .pth files do not run;
        - only pytest plugins installed outside the agent's user site are loaded;
        - `-c /dev/null --rootdir=/tests --confcutdir=/tests`: no pytest.ini or conftest.py
          above /tests.
        Only a test.sh whose SHA-256 is in _KNOWN_TEST_RUNNERS_SHA256 is replaced; any other
        runs unchanged, with a warning. The task store is never modified.

        It relies on the agent not being able to write the image's files, true only without
        --fakeroot (singularity_fakeroot: false): the image is root-owned and the agent runs
        as the host uid. Under --fakeroot the agent is root in the container and can replace
        the image's pytest, plugins or site-packages, which this does not protect against.
        """
        test_sh = staged_tests / "test.sh"
        if not test_sh.exists():
            return
        content = test_sh.read_bytes()
        if hashlib.sha256(content).hexdigest() not in _KNOWN_TEST_RUNNERS_SHA256:
            self.logger.warning(f"{test_sh.name} is not a known test runner: running it unchanged (not hardened)")
            return
        if self._fakeroot:
            self.logger.warning(
                "singularity_fakeroot is on: the agent can write the image's site-packages, "
                "so the hardened test runner does not keep it from replacing pytest"
            )
        test_sh.write_text(_HARDENED_TEST_RUNNER)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        """Download a file from the container via staging directory."""
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Copy to staging in container
        filename = Path(source_path).name
        staging_path = f"/staging/download_{filename}"
        result = await self.exec(f"cp {source_path} {staging_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to download file: {error_output}")

        # Copy from staging to target
        staging_file = self._staging_dir / f"download_{filename}"
        if staging_file.exists():
            shutil.copy2(staging_file, target)
            staging_file.unlink()
        else:
            raise RuntimeError(f"File not found in staging: {staging_file}")

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        """Download a directory from the container via staging directory."""
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)

        # Copy to staging in container
        dirname = Path(source_dir).name
        staging_path = f"/staging/download_{dirname}"
        result = await self.exec(f"cp -r {source_dir} {staging_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to download directory: {error_output}")

        # Copy from staging to target
        staging_subdir = self._staging_dir / f"download_{dirname}"
        if staging_subdir.exists():
            # Copy contents
            for item in staging_subdir.iterdir():
                dest = target / item.name
                if item.is_dir():
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
            shutil.rmtree(staging_subdir)
        else:
            raise RuntimeError(f"Directory not found in staging: {staging_subdir}")
