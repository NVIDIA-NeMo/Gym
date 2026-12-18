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

import hashlib
import io
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest


INSTALLER = Path(__file__).parents[1] / "install_pi_runtime.sh"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Pi requires Linux")
# On musl the installer looks for the task's C++ library where musl's loader does; this host may lack it there.
MUSL_LIBSTDCXX = (
    [] if any(Path(d, "libstdc++.so.6").exists() for d in ("/lib", "/usr/local/lib", "/usr/lib")) else ["libstdc++"]
)


@pytest.fixture
def sandbox(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Run the real installer with an isolated PATH and no access to the host package manager."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("bash", "uname", "getconf", "mkdir", "cp", "ln"):
        executable = shutil.which(name)
        if executable is None:
            pytest.skip(f"Installer test requires {name}")
        (bindir / name).symlink_to(executable)
    scripts = {
        "id": '#!/bin/bash\necho "${TEST_UID:-0}"\n',
        "apt-get": """#!/bin/bash
echo "$*" >> "$TEST_ROOT/packages.log"
if [ "$1" = install ]; then
  [ "${TEST_INSTALL_FAIL:-0}" = 0 ] || exit 100
  case " $* " in *" curl "*) cp "$TEST_ROOT/curl" "$TEST_ROOT/bin/curl" ;; esac
fi
""",
    }
    for name, script in scripts.items():
        (bindir / name).write_text(script)
        (bindir / name).chmod(0o755)
    # Stop at the first download: neither apt nor external network requests are real in these tests.
    curl = tmp_path / "curl"
    curl.write_text('#!/bin/bash\necho "$*" > "$TEST_ROOT/download.log"\nexit 19\n')
    curl.chmod(0o755)
    return tmp_path, os.environ | {"PATH": str(bindir), "TEST_ROOT": str(tmp_path)}


def run_installer(root: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(root / "bin/bash"), str(INSTALLER), str(root / "runtime"), "0.80.2"],
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )


@pytest.fixture
def musl_sandbox(sandbox: tuple[Path, dict[str, str]]) -> tuple[Path, dict[str, str]]:
    root, env = sandbox
    (root / "bin/getconf").unlink()
    (root / "bin/uname").unlink()
    for name, script in {
        "uname": '#!/bin/bash\nif [ "$1" = -m ]; then echo x86_64; else echo Linux; fi\n',
        "getconf": "#!/bin/bash\nexit 1\n",
        "ldd": "#!/bin/bash\necho 'musl libc (x86_64)' >&2\nexit 1\n",
        "apk": '#!/bin/bash\necho "$*" >> "$TEST_ROOT/packages.log"\ncp "$TEST_ROOT/curl" "$TEST_ROOT/bin/curl"\n',
    }.items():
        (root / "bin" / name).write_text(script)
        (root / "bin" / name).chmod(0o755)
    return root, env


def test_missing_curl_is_installed_before_downloading_node(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert (root / "packages.log").read_text().splitlines() == [
        "update",
        "install -y --no-install-recommends curl ca-certificates",
    ]
    assert "https://nodejs.org/dist/v22.19.0/node-v22.19.0-linux-" in (root / "download.log").read_text()
    assert not (root / "runtime/ready").exists()


def test_existing_curl_does_not_install_packages(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    shutil.copy(root / "curl", root / "bin/curl")
    result = run_installer(root, env | {"TEST_UID": "1000"})
    assert result.returncode == 19, result.stderr
    assert (root / "download.log").exists()
    assert not (root / "packages.log").exists()


@pytest.mark.parametrize("missing", ["root", "apt-get"])
def test_missing_curl_without_bootstrap_support_explains_remedy(
    sandbox: tuple[Path, dict[str, str]], missing: str
) -> None:
    root, env = sandbox
    if missing == "root":
        env["TEST_UID"] = "1000"
    else:
        (root / "bin/apt-get").unlink()
    result = run_installer(root, env)
    assert result.returncode == 1
    assert "Pi requires curl ca-certificates: preinstall these packages" in result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


def test_package_failure_stops_before_download(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    result = run_installer(root, env | {"TEST_INSTALL_FAIL": "1"})
    assert result.returncode == 100
    assert not (root / "download.log").exists()
    assert not (root / "runtime/ready").exists()


def test_cached_runtime_needs_no_package_installation(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    (root / "runtime").mkdir()
    (root / "runtime/ready").touch()
    result = run_installer(root, env)
    assert result.returncode == 0, result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


def test_unknown_libc_explains_failure_before_install(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    getconf = root / "bin/getconf"
    getconf.unlink()
    getconf.write_text('#!/bin/bash\necho "getconf: GNU_LIBC_VERSION: unknown variable" >&2\nexit 1\n')
    getconf.chmod(0o755)
    result = run_installer(root, env)
    assert result.returncode == 1
    assert "could not identify the sandbox libc" in result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


def test_musl_installs_curl_with_apk_and_selects_musl_node(musl_sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = musl_sandbox
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert (root / "packages.log").read_text().splitlines() == [
        " ".join(["add --no-cache curl ca-certificates", *MUSL_LIBSTDCXX])
    ]
    assert (
        "https://unofficial-builds.nodejs.org/download/release/v22.19.0/node-v22.19.0-linux-x64-musl.tar.gz"
        in (root / "download.log").read_text()
    )
    assert not (root / "runtime/ready").exists()


def test_musl_existing_dependencies_need_no_root(musl_sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = musl_sandbox
    shutil.copy(root / "curl", root / "bin/curl")
    result = run_installer(root, env | {"TEST_UID": "1000"})
    assert not (root / "packages.log").exists()
    if MUSL_LIBSTDCXX:
        assert result.returncode == 1
        assert "Pi requires libstdc++: preinstall these packages" in result.stderr
        return
    assert result.returncode == 19, result.stderr
    assert "linux-x64-musl.tar.gz" in (root / "download.log").read_text()


def test_musl_arm64_explains_unavailable_build(musl_sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = musl_sandbox
    (root / "bin/uname").unlink()
    (root / "bin/uname").write_text('#!/bin/bash\nif [ "$1" = -m ]; then echo aarch64; else echo Linux; fi\n')
    (root / "bin/uname").chmod(0o755)
    result = run_installer(root, env)
    assert result.returncode == 1
    assert "Node 22.19.0 musl build supports x86_64 only" in result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


# A stand-in for Node: npm-cli.js install lays out the package and its bin link as npm does on Linux, and running a
# script prints its contents, so the bin link prints the version it installed.
FAKE_NODE = """#!/bin/bash
echo "$*" >> "$TEST_ROOT/node.log"
case "$1" in
  --version) echo v22.19.0 ;;
  */npm-cli.js)
    prefix=$4
    version=${!#}
    package="$prefix/node_modules/@earendil-works/pi-coding-agent"
    mkdir -p "$package/dist/bundle" "$prefix/node_modules/.bin"
    echo "${version##*@}" > "$package/dist/bundle/cli.js"
    [ "${TEST_NO_BIN_LINK:-0}" = 1 ] || ln -s ../@earendil-works/pi-coding-agent/dist/bundle/cli.js \\
      "$prefix/node_modules/.bin/pi"
    ;;
  *) cat "$1" ;;
esac
"""


def _add_executable(archive: tarfile.TarFile, name: str, body: str) -> None:
    data = body.encode()
    info = tarfile.TarInfo(f"node-v22.19.0-linux-x64/{name}")
    info.size, info.mode = len(data), 0o755
    archive.addfile(info, io.BytesIO(data))


@pytest.fixture
def downloads(sandbox: tuple[Path, dict[str, str]]) -> tuple[Path, dict[str, str]]:
    """Serve a Node archive and its checksum from local files instead of nodejs.org."""
    root, env = sandbox
    for name in ("awk", "sha256sum", "tar", "gzip", "cat", "touch"):
        executable = shutil.which(name)
        if executable is None:
            pytest.skip(f"Installer test requires {name}")
        (root / "bin" / name).symlink_to(executable)
    served = root / "served"
    served.mkdir()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        _add_executable(archive, "bin/node", FAKE_NODE)
        _add_executable(archive, "lib/node_modules/npm/bin/npm-cli.js", "")
    (served / "node-v22.19.0-linux-x64.tar.gz").write_bytes(buffer.getvalue())
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    (served / "SHASUMS256.txt").write_text(f"{digest}  node-v22.19.0-linux-x64.tar.gz\n")
    curl = root / "bin/curl"
    curl.write_text('#!/bin/bash\nfor last; do :; done\ncp "$TEST_ROOT/served/${4##*/}" "$last"\n')
    curl.chmod(0o755)
    return root, env


@pytest.mark.skipif(platform.machine() != "x86_64", reason="The served Node archive is for x86_64")
@pytest.mark.parametrize("bin_link", [True, False])
def test_installer_checks_the_pinned_pi_through_its_bin_link(
    downloads: tuple[Path, dict[str, str]], bin_link: bool
) -> None:
    # Pi 1.x moved its executable to dist/bundle/cli.js; the installer runs it through npm's .bin/pi link.
    root, env = downloads
    result = run_installer(root, env | {"TEST_NO_BIN_LINK": "0" if bin_link else "1"})
    runtime = root / "runtime"
    if bin_link:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[-1] == "0.80.2"
        assert (runtime / "ready").exists()
        # A task's npm config cannot turn the bin link off.
        assert "--bin-links" in (root / "node.log").read_text().split()
    else:
        assert result.returncode != 0
        assert not (runtime / "ready").exists()
    assert f"{runtime}/pi/node_modules/.bin/pi --version" in (root / "node.log").read_text().splitlines()
