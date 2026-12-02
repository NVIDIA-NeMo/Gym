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
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

from nemo_gym.utils.install_lock import adopt_recorded_install, ensure_selected_npm_cli, install_lock, record_install


LOG = logging.getLogger(__name__)

_CODEX_PKG = "@openai/codex"
_NODE_VERSION = "22.15.0"
_NODE_ARCH = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x64"
_NODE_DIST_URL = f"https://nodejs.org/dist/v{_NODE_VERSION}/node-v{_NODE_VERSION}-linux-{_NODE_ARCH}.tar.xz"
_LOCAL_PREFIX = Path(__file__).parent / ".codex_node"
# Beside the toolchain directory rather than in it, because an interrupted install's cleanup removes that directory.
_INSTALL_LOCK = _LOCAL_PREFIX.with_name(_LOCAL_PREFIX.name + ".lock")
_INSTALL_RECORD = _LOCAL_PREFIX.with_name(_LOCAL_PREFIX.name + ".installed")


def _npm_install(npm_bin: str, version: str | None) -> None:
    pkg = f"{_CODEX_PKG}@{version}" if version else f"{_CODEX_PKG}@latest"
    subprocess.run([npm_bin, "install", "-g", pkg], check=True)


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


def ensure_node() -> None:
    """Ensure ``node`` is on PATH, installing a local Linux Node.js if necessary."""
    if shutil.which("node"):
        return
    bin_dir = _install_node_locally()
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def ensure_codex(version: str | None = None) -> None:
    """Ensure ``codex`` is on PATH, installing it if necessary."""
    if ensure_selected_npm_cli(
        _CODEX_PKG, "codex", version, install_node=_install_node_locally, node_lock=_INSTALL_LOCK
    ):
        return
    if shutil.which("codex"):
        return

    # Check ~/.local/bin
    local_bin = Path.home() / ".local" / "bin"
    if (local_bin / "codex").is_file():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")
        return

    # With num_workers > 1, every worker installs on its own first local call, and those calls can arrive together.
    # One worker installs while the others wait here, then they reuse the install it recorded.
    with install_lock(_INSTALL_LOCK):
        if not adopt_recorded_install(_INSTALL_RECORD, "codex", version=version):
            _install_codex(version, local_bin)
            record_install(_INSTALL_RECORD, Path(shutil.which("codex")).parent, version=version)
    LOG.info("codex is ready at %s", shutil.which("codex"))


def _install_codex(version: str | None, local_bin: Path) -> None:
    npm = shutil.which("npm")
    if npm:
        LOG.info("installing codex via system npm (%s)", npm)
        _npm_install(npm, version)
    else:
        LOG.info("npm not found; installing local Node.js")
        bin_dir = _install_node_locally()
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError(f"npm not found after local Node.js install in {bin_dir}")
        _npm_install(npm, version)

    # npm install -g may put the binary in a prefix not yet on PATH. `npm bin -g` was removed in
    # npm >= 9 (Node 22.15 ships npm 10), so resolve the global prefix and append its bin dir.
    if not shutil.which("codex"):
        npm_prefix = subprocess.run(
            [shutil.which("npm") or "npm", "prefix", "-g"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        npm_bin_dir = str(Path(npm_prefix) / "bin") if npm_prefix else ""
        if npm_bin_dir and Path(npm_bin_dir).is_dir():
            os.environ["PATH"] = npm_bin_dir + os.pathsep + os.environ.get("PATH", "")

    # Also check ~/.local/bin after install
    if not shutil.which("codex") and (local_bin / "codex").is_file():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")

    if not shutil.which("codex"):
        raise RuntimeError("codex install appeared to succeed but 'codex' is still not on PATH")
