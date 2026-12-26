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

import logging
import os
import platform
import re
import shlex
import shutil
import subprocess
import tarfile
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path

from nemo_gym.utils.install_lock import adopt_recorded_install, install_lock, record_install


LOG = logging.getLogger(__name__)

_PI_PKG = "@earendil-works/pi-coding-agent"
_NODE_VERSION = "22.19.0"
_NODE_ARCH = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x64"
_NODE_DIST_URL = f"https://nodejs.org/dist/v{_NODE_VERSION}/node-v{_NODE_VERSION}-linux-{_NODE_ARCH}.tar.xz"
_LOCAL_PREFIX = Path(__file__).parent / f".pi_node-{_NODE_VERSION}"
# Beside the toolchain directory rather than in it, because an interrupted install's cleanup removes that directory.
_INSTALL_LOCK = _LOCAL_PREFIX.with_name(_LOCAL_PREFIX.name + ".lock")
_INSTALL_RECORD = _LOCAL_PREFIX.with_name(_LOCAL_PREFIX.name + ".installed")


def _npm_install(npm_bin: str, version: str | None) -> None:
    pkg = f"{_PI_PKG}@{version}" if version else f"{_PI_PKG}@latest"
    for attempt in range(1, 4):
        try:
            subprocess.run([npm_bin, "install", "-g", pkg], check=True)
            return
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            LOG.warning("npm install %s failed (attempt %d/3), retrying", pkg, attempt)
            time.sleep(2 * attempt)


def _npm_global_bin(npm_bin: str) -> str | None:
    prefix = subprocess.run([npm_bin, "prefix", "-g"], capture_output=True, text=True).stdout.strip()
    return str(Path(prefix) / "bin") if prefix else None


def _install_node_locally() -> Path:
    complete = _LOCAL_PREFIX / ".complete"
    if complete.is_file():
        return _LOCAL_PREFIX / "bin"

    # The marker is written last, so a toolchain without it is left from an interrupted install.
    shutil.rmtree(_LOCAL_PREFIX, ignore_errors=True)
    _LOCAL_PREFIX.mkdir(parents=True, exist_ok=True)
    tarball = _LOCAL_PREFIX / "node.tar.xz"

    LOG.info("downloading Node.js %s", _NODE_VERSION)
    urllib.request.urlretrieve(_NODE_DIST_URL, tarball)  # noqa: S310

    with tarfile.open(tarball, "r:xz") as tf:
        tf.extractall(_LOCAL_PREFIX, filter="data")

    nested = next(p for p in _LOCAL_PREFIX.iterdir() if p.is_dir() and p.name.startswith("node-"))
    for item in nested.iterdir():
        item.rename(_LOCAL_PREFIX / item.name)
    nested.rmdir()
    tarball.unlink(missing_ok=True)
    complete.touch()
    return _LOCAL_PREFIX / "bin"


def ensure_pi(
    version: str | None = None, *, command: Sequence[str] = ("pi",), env: Mapping[str, str] | None = None
) -> None:
    """Ensure ``pi`` is on PATH, installing it via npm if necessary, and check an exact ``version`` pin.

    The check runs ``command --version`` with ``env`` over this process's environment, the launcher and environment
    overrides that local runs use, so it sees the Pi that will run. A version that is not exact, such as ``latest``
    or an npm range, is installed as given and not checked.
    """
    local_bin = Path.home() / ".local" / "bin"
    if not shutil.which("pi"):
        if (local_bin / "pi").is_file():
            os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")
        else:
            # Other workers may be installing the same release on their first local call.
            with install_lock(_INSTALL_LOCK):
                if not adopt_recorded_install(_INSTALL_RECORD, "pi", version=version):
                    _install_pi(version, local_bin)
                    record_install(_INSTALL_RECORD, Path(shutil.which("pi")).parent, version=version)

    if version and re.fullmatch(r"\d+\.\d+\.\d+", version):
        _check_pi_version(version, list(command), {**os.environ, **(env or {})})
    LOG.info("pi is ready at %s", shutil.which("pi"))


def read_pi_version(command: Sequence[str], env: Mapping[str, str], *, expected: str | None = None) -> str:
    """Read the version of the same launcher and environment that will run Pi."""
    try:
        result = subprocess.run(
            [*command, "--version"], capture_output=True, text=True, errors="replace", timeout=30, env=env
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(str(error)) from error
    version = result.stdout.strip()
    if result.returncode == 0 and version and (expected is None or expected == version):
        return version
    got = version or "no version"
    if result.returncode:
        got += f" (exit code {result.returncode})"
    if result.stderr.strip():
        got += f"; stderr: {result.stderr.strip()}"
    raise RuntimeError(got)


def _check_pi_version(version: str, command: list[str], env: dict[str, str]) -> None:
    try:
        read_pi_version(command, env, expected=version)
        return
    except RuntimeError as error:
        got = str(error)
    where = shutil.which(command[0], path=env.get("PATH")) or command[0]
    raise RuntimeError(
        f"Expected Pi {version} from {shlex.join(command)} ({where}); install {_PI_PKG}@{version} with npm "
        f"and check pi --version. Got: {got}"
    )


def _install_pi(version: str | None, local_bin: Path) -> None:
    npm = shutil.which("npm")
    if npm:
        LOG.info("installing pi via system npm (%s)", npm)
        _npm_install(npm, version)
    else:
        LOG.info("npm not found; installing local Node.js")
        bin_dir = _install_node_locally()
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError(f"npm not found after local Node.js install in {bin_dir}")
        _npm_install(npm, version)

    if not shutil.which("pi"):
        npm_bin_dir = _npm_global_bin(shutil.which("npm") or "npm")
        if npm_bin_dir and Path(npm_bin_dir).is_dir():
            os.environ["PATH"] = npm_bin_dir + os.pathsep + os.environ.get("PATH", "")

    if not shutil.which("pi") and (local_bin / "pi").is_file():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")

    if not shutil.which("pi"):
        raise RuntimeError("pi install appeared to succeed but 'pi' is still not on PATH")
