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

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from responses_api_agents.openclaw_agent.app import _EXEC_HELPER_CHECK
from responses_api_agents.openclaw_agent.setup_openclaw import DEFAULT_NODE_VERSION


INSTALLER = Path(__file__).parents[1] / "install_openclaw_runtime.sh"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="OpenClaw sandbox execution requires Linux")


@pytest.fixture
def sandbox(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Run the real installer with an isolated PATH and no access to the host package manager."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("bash", "uname", "getconf", "mkdir", "cp", "tar", "gzip", "sha256sum", "flock", "awk", "sleep"):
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
  cp "$TEST_ROOT/curl" "$TEST_ROOT/bin/curl"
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
        [str(root / "bin/bash"), str(INSTALLER), str(root / "runtime"), "2026.6.11"],
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )


def test_missing_curl_is_installed_before_downloading_node(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert (root / "packages.log").read_text().splitlines() == [
        "update",
        "install -y --no-install-recommends curl ca-certificates tar gzip coreutils gawk",
    ]
    assert "https://nodejs.org/dist/v24.22.3/node-v24.22.3-linux-" in (root / "download.log").read_text()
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
    assert "Preinstall curl, ca-certificates" in result.stderr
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
    (root / "runtime/ready").write_text("2026.6.11")
    (root / "runtime/node/bin").mkdir(parents=True)
    node = root / "runtime/node/bin/node"
    node.write_text('#!/bin/bash\nprintf "%s\\n" "$HOME" > "$TEST_ROOT/runtime-home"\necho "2026.6.11"\n')
    node.chmod(0o755)
    result = run_installer(root, env)
    assert result.returncode == 0, result.stderr
    assert (root / "runtime-home").read_text().strip() == str(root / "runtime/home")
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


def test_download_failure_identifies_command_and_exit_status(sandbox):
    root, env = sandbox
    shutil.copy(root / "curl", root / "bin/curl")
    result = run_installer(root, env)
    assert result.returncode == 19
    assert "failed (exit 19)" in result.stderr
    assert "curl -fsSL --retry 3" in result.stderr
    assert not (root / "runtime/ready").exists()


def test_missing_install_lock_explains_prerequisite(sandbox):
    root, env = sandbox
    (root / "bin/flock").unlink()
    result = run_installer(root, env | {"TEST_UID": "1000"})
    assert result.returncode == 1
    assert "requires util-linux" in result.stderr
    assert not (root / "download.log").exists()


def test_concurrent_installs_share_one_verified_runtime(sandbox):
    """Run two real shell installers/locks with deterministic download/npm substitutes."""
    root, env = sandbox
    bindir = root / "bin"
    replacements = {
        "curl": '#!/bin/bash\nfor last; do :; done\n: > "$last"\necho download >> "$TEST_ROOT/downloads"\n',
        "sha256sum": "#!/bin/bash\nwhile read -r line; do :; done\n",
        "tar": "#!/bin/bash\nexit 0\n",
    }
    for name, script in replacements.items():
        path = bindir / name
        path.unlink(missing_ok=True)
        path.write_text(script)
        path.chmod(0o755)
    node = root / "runtime/node/bin/node"
    node.parent.mkdir(parents=True)
    node.write_text("""#!/bin/bash
case "$1" in
  */npm-cli.js) echo install >> "$TEST_ROOT/npm-installs"; sleep 0.3 ;;
  -e) case "$2" in
        *proc-safe*) echo helper-check >> "$TEST_ROOT/helper-checks" ;;
        *) echo version-check >> "$TEST_ROOT/version-checks" ;;
      esac ;;
  *) echo 2026.6.11 ;;
esac
""")
    node.chmod(0o755)
    command = [str(bindir / "bash"), str(INSTALLER), str(root / "runtime"), "2026.6.11"]
    processes = [subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    try:
        for process in processes:
            stdout, stderr = process.communicate(timeout=10)
            assert process.returncode == 0, (stdout, stderr)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    assert (root / "npm-installs").read_text().splitlines() == ["install"]
    assert len((root / "downloads").read_text().splitlines()) == 2
    assert len((root / "version-checks").read_text().splitlines()) == 2
    # Both the installer and the process that reuses its runtime check the exec tool's compiled process helper.
    assert len((root / "helper-checks").read_text().splitlines()) == 2
    assert (root / "runtime/ready").read_text().strip() == "2026.6.11"


@pytest.mark.parametrize("cached", [False, True], ids=["fresh_install", "cached_runtime"])
def test_runtime_whose_exec_helper_does_not_load_is_refused(sandbox, cached):
    """OpenClaw 2026.11.5's exec tool needs a compiled helper that needs glibc 2.33; an older image fails setup."""
    root, env = sandbox
    bindir = root / "bin"
    replacements = {
        "curl": '#!/bin/bash\nfor last; do :; done\n: > "$last"\n',
        "sha256sum": "#!/bin/bash\nwhile read -r line; do :; done\n",
        "tar": "#!/bin/bash\nexit 0\n",
    }
    for name, script in replacements.items():
        path = bindir / name
        path.unlink(missing_ok=True)
        path.write_text(script)
        path.chmod(0o755)
    node = root / "runtime/node/bin/node"
    node.parent.mkdir(parents=True)
    node.write_text("""#!/bin/bash
case "$1" in
  */npm-cli.js) ;;
  -e) case "$2" in *proc-safe*) exit 4 ;; esac ;;
  *) echo 2026.6.11 ;;
esac
""")
    node.chmod(0o755)
    if cached:
        (root / "runtime/ready").write_text("2026.6.11")

    result = run_installer(root, env)

    assert result.returncode == 3, result.stderr
    assert "OpenClaw 2026.6.11 cannot run its exec tool in this image" in result.stderr
    assert "glibc 2.33" in result.stderr


def test_missing_awk_explains_prerequisite_before_download(sandbox):
    root, env = sandbox
    shutil.copy(root / "curl", root / "bin/curl")
    (root / "bin/awk").unlink()
    result = run_installer(root, env | {"TEST_UID": "1000"})
    assert result.returncode == 1
    assert "prerequisites missing: awk" in result.stderr
    assert "gawk" in result.stderr
    assert not (root / "download.log").exists()


def _replace_command(root: Path, name: str, script: str) -> None:
    path = root / "bin" / name
    path.unlink(missing_ok=True)
    path.write_text("#!/bin/bash\n" + script)
    path.chmod(0o755)


def _use_musl_platform(root: Path, *, architecture: str = "x86_64") -> None:
    """Simulate libc detection without using host package managers or downloads."""
    _replace_command(root, "getconf", "exit 1\n")
    _replace_command(root, "ldd", "echo 'musl libc' >&2\nexit 1\n")
    _replace_command(root, "uname", f'case "$1" in -s) echo Linux;; -m) echo {architecture};; esac\n')
    # The task image has its existing C++ library, but our private Node may need a newer version.
    _replace_command(
        root,
        "apk",
        '[ "$1" != info ] || exit 0\necho "$*" >> "$TEST_ROOT/packages.log"\ncp "$TEST_ROOT/curl" "$TEST_ROOT/bin/curl"\n',
    )


@pytest.mark.parametrize("bootstrap", [False, True])
def test_musl_uses_pinned_x64_archive_and_apk(sandbox: tuple[Path, dict[str, str]], bootstrap: bool) -> None:
    root, env = sandbox
    _use_musl_platform(root)
    if not bootstrap:
        shutil.copy(root / "curl", root / "bin/curl")
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert (
        "https://unofficial-builds.nodejs.org/download/release/v24.22.3/node-v24.22.3-linux-x64-musl.tar.gz"
        in (root / "download.log").read_text()
    )
    if bootstrap:
        assert (root / "packages.log").read_text().splitlines() == [
            "add --no-cache curl ca-certificates tar gzip coreutils gawk"
        ]
    else:
        assert not (root / "packages.log").exists()
    assert not (root / "runtime/ready").exists()


def test_musl_arm64_is_rejected_before_installation(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    _use_musl_platform(root, architecture="aarch64")
    result = run_installer(root, env)
    assert result.returncode == 1, result.stderr
    assert "musl build supports x86_64 only" in result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


@pytest.mark.parametrize("checksum_ok", [True, False])
def test_old_musl_cpp_repair_is_private_and_checksum_gated(
    sandbox: tuple[Path, dict[str, str]], checksum_ok: bool
) -> None:
    root, env = sandbox
    _use_musl_platform(root)
    commands = {
        "curl": """for last; do :; done
echo "$*" >> "$TEST_ROOT/download.log"
if [[ "$*" == *SHASUMS256* ]]; then
  echo 'stub  node-v24.22.3-linux-x64-musl.tar.gz' > "$last"
else
  echo fixture > "$last"
fi
""",
        "sha256sum": """while IFS= read -r line; do
  printf '%s\\n' "$line" >> "$TEST_ROOT/checksums.log"
  if [[ "$line" == *libstdc++.apk ]]; then exit "$TEST_APK_CHECKSUM_STATUS"; fi
done
""",
        "tar": 'echo "$*" >> "$TEST_ROOT/extract.log"\n',
        "patchelf": 'echo "$*" >> "$TEST_ROOT/patchelf.log"\n: > "$TEST_ROOT/patched"\n',
    }
    for name, script in commands.items():
        _replace_command(root, name, script)
    node = root / "runtime/node/bin/node"
    node.parent.mkdir(parents=True)
    node.write_text("""#!/bin/bash
case "$1" in
  --version) [ -f "$TEST_ROOT/patched" ] || exit 1; echo v24.22.3;;
  */npm-cli.js) echo install >> "$TEST_ROOT/npm.log";;
  *) echo '2026.6.11';;
esac
""")
    node.chmod(0o755)
    result = run_installer(root, env | {"TEST_APK_CHECKSUM_STATUS": "0" if checksum_ok else "1"})
    assert (
        "3cf66a7164240ef590106496d3c75f486bac46cba9cf2198c0c3b318c53ad027  libstdc++.apk"
        in (root / "checksums.log").read_text()
    )
    if not checksum_ok:
        assert result.returncode != 0
        assert not (root / "patchelf.log").exists()
        assert not (root / "npm.log").exists()
        assert not (root / "runtime/ready").exists()
        assert "libstdc++.apk" not in (root / "extract.log").read_text()
        return
    assert result.returncode == 0, result.stderr
    assert (root / "patchelf.log").read_text().splitlines() == [f"--set-rpath $ORIGIN/../../libstdcpp/usr/lib {node}"]
    assert "-xzf libstdc++.apk -C libstdcpp usr/lib" in (root / "extract.log").read_text()
    assert (root / "npm.log").read_text().splitlines() == ["install"]
    assert (root / "runtime/ready").exists()
    assert not (root / "packages.log").exists()


_NEWER_GLIBC = {
    "x86_64": (
        "amd64",
        "x86_64-linux-gnu",
        "ld-linux-x86-64.so.2",
        "ba4f88f73dbc3ae9055f3c20f4523bfdbaf1ad13ff95e258924f77d20b4fbedf",  # pragma: allowlist secret
        "ce84f2447fb7a8679e58bc54a20dc2b01b37b5802e12c57eece772a6f14bf3f0",  # pragma: allowlist secret
    ),
    "aarch64": (
        "arm64",
        "aarch64-linux-gnu",
        "ld-linux-aarch64.so.1",
        "01f4330719fd4f65580e16ea5a0527f372fca750e8f588d26deaf09f2d3b1cf4",  # pragma: allowlist secret
        "ae13e2effe077e829be759182396b931d8f85cfb9cfe9d49385516ea367ef7b2",  # pragma: allowlist secret
    ),
}


def _old_glibc_image(root: Path) -> tuple[Path, tuple[str, str, str, str, str]]:
    """Stand-ins for an image whose glibc cannot load the exec helper until Node.js is pointed at a newer one.

    Returns the runtime's ``node`` and this machine's ``_NEWER_GLIBC`` entry.
    """
    machine = os.uname().machine
    if machine not in _NEWER_GLIBC:
        pytest.skip(f"no newer glibc is pinned for {machine}")
    _, libraries, loader, _, _ = _NEWER_GLIBC[machine]
    (root / "bin/rm").symlink_to(shutil.which("rm"))
    # Stands in for patchelf: the exec helper loads once it has pointed node at the newer glibc's loader.
    patchelf = root / "patchelf-stand-in"
    patchelf.write_text(
        '#!/bin/bash\necho "$*" >> "$TEST_ROOT/patchelf.log"\n'
        '[ "$1" != --set-interpreter ] || : > "$TEST_ROOT/patched"\n'
    )
    patchelf.chmod(0o755)
    commands = {
        "curl": 'for last; do :; done\necho "$*" >> "$TEST_ROOT/download.log"\necho fixture > "$last"\n',
        "sha256sum": """while IFS= read -r line; do
  printf '%s\\n' "$line" >> "$TEST_ROOT/checksums.log"
  if [[ "$line" == *libc6.deb ]]; then exit "$TEST_GLIBC_CHECKSUM_STATUS"; fi
done
""",
        # Unpacking patchelf's archive leaves its binary; every other archive is a fixture.
        "tar": """echo "$*" >> "$TEST_ROOT/extract.log"
if [[ "$*" == *patchelf.tar.gz* ]]; then
  mkdir -p patchelf/bin
  cp "$TEST_ROOT/patchelf-stand-in" patchelf/bin/patchelf
fi
""",
        "dpkg-deb": f'echo "$*" >> "$TEST_ROOT/dpkg.log"\nmkdir -p "$3/lib/{libraries}"\n'
        f': > "$3/lib/{libraries}/libc.so.6"\n: > "$3/lib/{libraries}/{loader}"\n',
    }
    for name, script in commands.items():
        _replace_command(root, name, script)
    node = root / "runtime/node/bin/node"
    node.parent.mkdir(parents=True)
    node.write_text("""#!/bin/bash
case "$1" in
  */npm-cli.js) ;;
  -e) case "$2" in *proc-safe*) [ -f "$TEST_ROOT/patched" ] || exit 4 ;; esac ;;
  *) echo 2026.6.11 ;;
esac
""")
    node.chmod(0o755)
    return node, _NEWER_GLIBC[machine]


@pytest.mark.parametrize("checksum_ok", [True, False])
def test_old_glibc_gets_a_private_newer_one_that_is_checksum_gated(
    sandbox: tuple[Path, dict[str, str]], checksum_ok: bool
) -> None:
    """An image whose glibc cannot load the exec helper gets a pinned newer glibc that only our Node.js uses."""
    root, env = sandbox
    node, (package_arch, libraries, loader, package_sha256, patchelf_sha256) = _old_glibc_image(root)

    result = run_installer(root, env | {"TEST_GLIBC_CHECKSUM_STATUS": "0" if checksum_ok else "1"})

    assert f"{package_sha256}  libc6.deb" in (root / "checksums.log").read_text()
    assert f"libc6_2.36-9+deb12u14_{package_arch}.deb" in (root / "download.log").read_text()
    if not checksum_ok:
        assert result.returncode not in (0, 3), result.stderr
        assert not (root / "dpkg.log").exists()
        assert not (root / "patchelf.log").exists()
        assert not (root / "runtime/ready").exists()
        return
    assert result.returncode == 0, result.stderr
    assert f"{patchelf_sha256}  patchelf.tar.gz" in (root / "checksums.log").read_text()
    runtime = root / "runtime"
    # Two calls in this order: patchelf 0.18.0 writes a file that does not start otherwise.
    assert (root / "patchelf.log").read_text().splitlines() == [
        f"--set-rpath {runtime}/glibc {node}",
        f"--set-interpreter {runtime}/glibc/{loader} {node}",
    ]
    assert sorted(os.listdir(runtime / "glibc")) == sorted([loader, "libc.so.6"])
    assert not (runtime / "libc6.deb").exists() and not (runtime / "patchelf").exists()
    assert (runtime / "ready").exists()
    assert not (root / "packages.log").exists()


def test_a_cached_runtime_whose_helper_does_not_load_gets_the_newer_glibc_once(
    sandbox: tuple[Path, dict[str, str]],
) -> None:
    """A runtime marked ready before a newer glibc was tried, as earlier installers left it, is repaired in place."""
    root, env = sandbox
    node, (_, _, loader, _, _) = _old_glibc_image(root)
    runtime = root / "runtime"
    (runtime / "ready").write_text("2026.6.11")
    env = env | {"TEST_GLIBC_CHECKSUM_STATUS": "0"}

    result = run_installer(root, env)

    assert result.returncode == 0, result.stderr
    assert (root / "patchelf.log").read_text().splitlines() == [
        f"--set-rpath {runtime}/glibc {node}",
        f"--set-interpreter {runtime}/glibc/{loader} {node}",
    ]
    assert sorted(os.listdir(runtime / "glibc")) == sorted([loader, "libc.so.6"])
    downloads = (root / "download.log").read_text()
    # Only the newer glibc and patchelf: Node.js and OpenClaw are not installed again.
    assert len(downloads.splitlines()) == 2 and "nodejs.org" not in downloads

    # The repaired runtime is then a cached one whose helper loads: nothing more is downloaded or patched.
    again = run_installer(root, env)

    assert again.returncode == 0, again.stderr
    assert (root / "download.log").read_text() == downloads
    assert len((root / "patchelf.log").read_text().splitlines()) == 2


def test_installer_pins_the_newer_glibc_the_uploaded_runtime_is_sent():
    """Both installers give an old image the same glibc and patchelf, pinned by the same checksums."""
    from responses_api_agents.openclaw_agent import sandbox_runtime

    installer = INSTALLER.read_text()
    assert f"libc6_{sandbox_runtime._GLIBC_VERSION}_" in installer
    assert sandbox_runtime._GLIBC_DOWNLOADS in installer
    assert f"{sandbox_runtime._PATCHELF_DOWNLOADS}/{sandbox_runtime._PATCHELF_VERSION}/" in installer
    for _, _, _, package_sha256, patchelf_sha256 in sandbox_runtime._NEWER_GLIBC.values():
        assert package_sha256 in installer and patchelf_sha256 in installer


def test_installer_checks_the_exec_helper_like_a_preinstalled_runtime():
    assert _EXEC_HELPER_CHECK in INSTALLER.read_text()


def test_installer_installs_the_default_node_release():
    """The agent names the sandbox runtime directory after DEFAULT_NODE_VERSION; the installer must install it."""
    assert f"node_version={DEFAULT_NODE_VERSION}\n" in INSTALLER.read_text()


DEPS_SCRIPTS = (
    ("responses_api_agents/openclaw_agent/scripts/openclaw_agent_deps.sh", "anyterminal", "2026.6.11"),
    ("responses_api_agents/anyswe_agent/setup_scripts/openclaw_agent_deps.sh", "anyswe", "2026.11.5"),
)


def _executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


@pytest.mark.parametrize(("script", "wrapper", "version"), DEPS_SCRIPTS)
@pytest.mark.parametrize(
    ("existing", "downloads"),
    [(None, True), ("v22.19.0", True), (f"v{DEFAULT_NODE_VERSION}", False), ("broken", True)],
)
def test_deps_script_replaces_a_node_that_is_not_the_pinned_release(
    tmp_path, script, wrapper, version, existing, downloads
):
    run_dir = tmp_path / "script"
    run_dir.mkdir()
    target = run_dir / "openclaw_agent_deps.sh"
    target.write_bytes((Path(__file__).resolve().parents[3] / script).read_bytes())
    (run_dir / "_portable_python.sh").write_text("install_portable_python() { :; }\ninstall_nemo_gym_deps() { :; }\n")
    deps = tmp_path / "deps"
    (deps / "bin").mkdir(parents=True)
    log = tmp_path / "calls.log"
    if existing == "broken":
        _executable(deps / "bin/node", "#!/bin/sh\nexit 1\n")
    elif existing:
        _executable(deps / "bin/node", f"#!/bin/sh\necho {existing}\n")
    tools = tmp_path / "tools"
    tools.mkdir()
    _executable(tools / "curl", f'#!/bin/sh\necho "curl $*" >> {log}\n')
    _executable(tools / "tar", f'#!/bin/sh\ncat >/dev/null\necho "tar $*" >> {log}\n')
    _executable(deps / "bin/npm", f'#!/bin/sh\necho "npm $*" >> {log}\n')
    _executable(deps / "bin/openclaw", f"#!/bin/sh\necho {version}\n")
    _executable(deps / "bin/python3", "#!/bin/sh\nexit 0\n")
    env = {
        "PATH": f"{tools}:/usr/bin:/bin",
        "DEPS_DIR": str(deps),
        "NEMO_GYM_ROOT": str(tmp_path),
        "NODE_ARCH": "linux-x64",
        "PORTABLE_PYTHON_SH": str(run_dir / "_portable_python.sh"),
    }
    result = subprocess.run(["bash", str(target)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    url = f"https://nodejs.org/dist/v{DEFAULT_NODE_VERSION}/node-v{DEFAULT_NODE_VERSION}-linux-x64.tar.xz"
    assert (f"curl -fsSL {url}" in calls) is downloads
    assert calls[-1] == f"npm install -g --prefix {deps} openclaw@{version}"
    preset = f"{wrapper}_openclaw"
    config = Path(__file__).resolve().parents[2] / f"{wrapper}_agent/configs/{preset}.yaml"
    settings = yaml.safe_load(config.read_text())[preset]["responses_api_agents"][f"{wrapper}_agent"]
    assert settings["agent_kwargs"]["openclaw_version"] == version
