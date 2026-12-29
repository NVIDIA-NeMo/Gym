# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest


INSTALLER = Path(__file__).parents[1] / "install_opencode_runtime.sh"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="OpenCode sandbox installer requires Linux")


@pytest.fixture
def sandbox(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Run the real installer with an isolated PATH and no access to the host package manager."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    tools = (
        "bash",
        "uname",
        "getconf",
        "mkdir",
        "cp",
        "tar",
        "gzip",
        "chmod",
        "rm",
        "sleep",
        "ln",
        "readlink",
    )
    for name in (*tools, "mktemp", "sha256sum", "mv"):
        executable = shutil.which(name)
        if executable is None:
            pytest.skip(f"Installer test requires {name}")
        (bindir / name).symlink_to(executable)
    scripts = {
        "rg": '#!/bin/bash\necho "ripgrep test fixture"\n',
        "id": '#!/bin/bash\necho "${TEST_UID:-0}"\n',
        "apt-get": """#!/bin/bash
echo "$*" >> "$TEST_ROOT/packages.log"
if [ "$1" = update ]; then
  [ "${TEST_UPDATE_FAIL:-0}" = 0 ] || exit 100
fi
if [ "$1" = install ]; then
  [ "${TEST_INSTALL_FAIL:-0}" = 0 ] || exit 100
  cp "$TEST_ROOT/curl" "$TEST_ROOT/bin/curl"
  if [ "${@: -1}" = ripgrep ]; then
    cp "$TEST_ROOT/ripgrep" "$TEST_ROOT/bin/rg"
  fi
fi
""",
    }
    for name, script in scripts.items():
        (bindir / name).write_text(script)
        (bindir / name).chmod(0o755)
    shutil.copy(bindir / "rg", tmp_path / "ripgrep")
    # Stop at the first download: neither apt nor external network requests are real in these tests.
    curl = tmp_path / "curl"
    curl.write_text('#!/bin/bash\necho "$*" > "$TEST_ROOT/download.log"\nexit 19\n')
    curl.chmod(0o755)
    # Isolate certificate locations without touching the machine's trust store.
    (tmp_path / "debian-ca.crt").write_text("test certificate bundle")
    (tmp_path / "install.sh").write_text(
        INSTALLER.read_text()
        .replace("/etc/ssl/certs/ca-certificates.crt", str(tmp_path / "debian-ca.crt"))
        .replace("/etc/pki/tls/certs/ca-bundle.crt", str(tmp_path / "rhel-ca.crt"))
    )
    return tmp_path, os.environ | {"PATH": str(bindir), "TEST_ROOT": str(tmp_path)}


def run_installer(root: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(root / "bin/bash"), str(root / "install.sh"), str(root / "runtime"), "1.17.11"],
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )


def test_missing_curl_is_installed_before_downloading_opencode(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert (root / "packages.log").read_text().splitlines() == [
        "update",
        "install -y --no-install-recommends curl",
    ]
    assert (
        "https://github.com/anomalyco/opencode/releases/download/v1.17.11/opencode-linux-"
        in (root / "download.log").read_text()
    )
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
    assert "preinstall them in the task image" in result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


def add_downloader(root: Path, name: str, version: str = "") -> None:
    """Add a wget or python3 that logs its arguments, writes no file and exits 21.

    wget answers --version; python3 answers the installer's check that it can fetch https with TEST_PYTHON_HTTPS
    (0, the default, when it can).
    """
    downloader = root / "bin" / name
    downloader.write_text(
        "#!/bin/bash\n"
        f'if [ "$1" = --version ]; then echo "{version}"; exit 0; fi\n'
        'if [ "$2" = "import ssl, urllib.request" ]; then exit "${TEST_PYTHON_HTTPS:-0}"; fi\n'
        f'echo "$*" >> "$TEST_ROOT/{name}.log"\n'
        "exit 21\n"
    )
    downloader.chmod(0o755)


def test_wget_downloads_opencode_in_an_image_without_curl(sandbox: tuple[Path, dict[str, str]]) -> None:
    """An image with GNU wget and no curl, which runs as another user than root, installs no package."""
    root, env = sandbox
    add_downloader(root, "wget", version="GNU Wget 1.21.4 built on linux-gnu.")
    result = run_installer(root, env | {"TEST_UID": "1000"})
    assert result.returncode == 21, result.stderr
    release = "https://github.com/anomalyco/opencode/releases/download/v1.17.11/opencode-linux-"
    assert f"-O {root}/runtime/opencode.tar.gz {release}" in (root / "wget.log").read_text()
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


def test_python_downloads_opencode_in_an_image_without_curl_and_wget(sandbox: tuple[Path, dict[str, str]]) -> None:
    """An image with Python 3 and neither curl nor GNU wget, not running as root, installs no package."""
    root, env = sandbox
    # BusyBox wget may fetch without verifying the server's certificate, so it is never used.
    add_downloader(root, "wget", version="BusyBox v1.36.1 multi-call binary.")
    add_downloader(root, "python3")
    result = run_installer(root, env | {"TEST_UID": "65534"})
    assert result.returncode == 21, result.stderr
    assert not (root / "wget.log").exists()
    # The download is tried three times, each with the release's URL and the archive's path.
    arguments = (root / "python3.log").read_text()
    assert arguments.count("https://github.com/anomalyco/opencode/releases/download/v1.17.11/opencode-linux-") == 3
    assert arguments.count(f" {root}/runtime/opencode.tar.gz\n") == 3
    assert "preinstall them in the task image" not in result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


def test_python_without_https_still_installs_curl(sandbox: tuple[Path, dict[str, str]]) -> None:
    """A Python 3 that cannot fetch https, for example one built without the ssl module, is not a downloader."""
    root, env = sandbox
    add_downloader(root, "python3")
    result = run_installer(root, env | {"TEST_PYTHON_HTTPS": "1"})
    assert result.returncode == 19, result.stderr
    assert not (root / "python3.log").exists()
    assert (root / "packages.log").read_text().splitlines() == ["update", "install -y --no-install-recommends curl"]


def test_busybox_wget_alone_still_installs_curl(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    add_downloader(root, "wget", version="BusyBox v1.36.1 multi-call binary.")
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert not (root / "wget.log").exists()
    assert "curl" in (root / "packages.log").read_text()
    assert (root / "download.log").exists()


def test_package_failure_stops_before_download(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    result = run_installer(root, env | {"TEST_INSTALL_FAIL": "1"})
    assert result.returncode == 100
    assert not (root / "download.log").exists()
    assert not (root / "runtime/ready").exists()


def test_cached_runtime_needs_no_package_installation(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    (root / "runtime").mkdir()
    (root / "runtime/opencode").write_text("#!/bin/bash\necho 1.17.11\n")
    (root / "runtime/opencode").chmod(0o755)
    result = run_installer(root, env)
    assert result.returncode == 0, result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


# A cached binary that prints the right version and then fails is unhealthy.
@pytest.mark.parametrize("probe", ["echo 1.17.10", "echo 1.17.11; exit 7"])
def test_wrong_or_unhealthy_cached_version_is_not_reused(sandbox, probe):
    root, env = sandbox
    (root / "runtime").mkdir()
    binary = root / "runtime/opencode"
    binary.write_text(f"#!/bin/bash\n{probe}\n")
    binary.chmod(0o755)
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert (root / "download.log").exists()


def test_rhel_certificate_bundle_does_not_require_root_or_package_manager(sandbox):
    root, env = sandbox
    (root / "debian-ca.crt").unlink()
    (root / "rhel-ca.crt").write_text("test RHEL bundle")
    (root / "bin/apt-get").unlink()
    (root / "bin/rg").unlink()
    shutil.copy(root / "curl", root / "bin/curl")
    result = run_installer(root, env | {"TEST_UID": "1000", "NG_OPENCODE_ALLOW_RIPGREP_DOWNLOAD": "1"})
    assert result.returncode == 19, result.stderr
    assert (root / "download.log").exists()
    assert not (root / "packages.log").exists()
    assert "OpenCode can download it on demand" in result.stderr


@pytest.mark.parametrize("tool", ["tar", "gzip"])
def test_missing_archive_tool_is_installed(sandbox, tool):
    root, env = sandbox
    (root / "bin" / tool).unlink()
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert f"install -y --no-install-recommends curl {tool}" in (root / "packages.log").read_text()


@pytest.mark.parametrize("cached", [False, True])
def test_ripgrep_is_provisioned_even_with_a_cached_opencode(sandbox, cached):
    root, env = sandbox
    (root / "bin/rg").unlink()
    if cached:
        (root / "runtime").mkdir()
        binary = root / "runtime/opencode"
        binary.write_text("#!/bin/bash\necho 1.17.11\n")
        binary.chmod(0o755)
    result = run_installer(root, env)
    assert result.returncode == (0 if cached else 19), result.stderr
    expected = [] if cached else ["update", "install -y --no-install-recommends curl"]
    assert (root / "packages.log").read_text().splitlines() == expected + [
        "update",
        "install -y --no-install-recommends ripgrep",
    ]
    assert (root / "bin/rg").exists()
    assert "OpenCode can download it on demand" not in result.stderr


@pytest.mark.parametrize("download", [False, True])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("unavailable", ["nonroot", "no_manager", "apt_update", "apt_install", "apk"])
def test_missing_ripgrep_fails_setup_unless_opencode_may_download_it(sandbox, download, cached, unavailable):
    root, env = sandbox
    (root / "bin/rg").unlink()
    shutil.copy(root / "curl", root / "bin/curl")
    if cached:
        (root / "runtime").mkdir()
        binary = root / "runtime/opencode"
        binary.write_text("#!/bin/bash\necho 1.17.11\n")
        binary.chmod(0o755)
    if unavailable == "nonroot":
        env["TEST_UID"] = "1000"
    elif unavailable == "no_manager":
        (root / "bin/apt-get").unlink()
        (root / "debian-ca.crt").unlink()
        (root / "rhel-ca.crt").write_text("test RHEL bundle")
    elif unavailable == "apt_update":
        env["TEST_UPDATE_FAIL"] = "1"
    elif unavailable == "apt_install":
        env["TEST_INSTALL_FAIL"] = "1"
    else:
        (root / "bin/apk").write_text("#!/bin/bash\nexit 100\n")
        (root / "bin/apk").chmod(0o755)
    if download:
        env["NG_OPENCODE_ALLOW_RIPGREP_DOWNLOAD"] = "1"
    runtime_binary = root / "runtime/opencode"
    cached_binary = runtime_binary.read_bytes() if cached else None
    result = run_installer(root, env)
    if download:
        assert result.returncode == (0 if cached else 19), result.stderr
        assert "OpenCode can download it on demand" in result.stderr
        assert (root / "download.log").exists() is not cached
    else:
        # Fails before OpenCode is downloaded or reused, naming every remedy.
        assert result.returncode == 1, result.stderr
        assert "OpenCode grep and glob tools need ripgrep" in result.stderr
        assert "sandbox_ripgrep_path" in result.stderr and "sandbox_ripgrep_download" in result.stderr
        assert not (root / "download.log").exists()
        # The cached runtime stays as it was, and no runtime appears when none was cached.
        assert (runtime_binary.read_bytes() if runtime_binary.exists() else None) == cached_binary
    if unavailable in {"nonroot", "no_manager"}:
        assert not (root / "packages.log").exists()


def cache_runtime(root: Path) -> None:
    (root / "runtime").mkdir()
    (root / "runtime/opencode").write_text("#!/bin/bash\necho 1.17.11\n")
    (root / "runtime/opencode").chmod(0o755)


def identity(pid: int) -> str:
    """The lock owner as the installer records it: PID and start time."""
    return f"{pid} {Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]}"


@pytest.mark.parametrize("owner", ["exited", "reused", "zombie"])
def test_number_of_a_killed_installer_does_not_block_the_queue(
    sandbox: tuple[Path, dict[str, str]], owner: str
) -> None:
    root, env = sandbox
    cache_runtime(root)
    process = subprocess.Popen(["true"] if owner == "exited" else ["sleep", "30"])
    try:
        if owner == "exited":
            process.wait()
            recorded = f"{process.pid} 1"
        elif owner == "zombie":
            # Killed but not yet reaped: /proc still lists it with the recorded start time.
            recorded = identity(process.pid)
            process.kill()
            deadline = time.monotonic() + 5
            while Path(f"/proc/{process.pid}/stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z":
                assert time.monotonic() < deadline, "the killed owner never became a zombie"
                time.sleep(0.01)
        else:
            # A live process that reuses the owner's PID started later, so it does not hold the lock.
            recorded = f"{process.pid} {int(identity(process.pid).split()[1]) - 1}"
        (root / "runtime.lock.d").mkdir()
        (root / "runtime.lock.d/1").symlink_to(recorded)
        result = run_installer(root, env)
        assert result.returncode == 0, result.stderr
        # The installer queued behind the dead owner's number and marked its own done.
        assert (root / "runtime.lock.d/2").is_symlink() and (root / "runtime.lock.d/2.done").exists()
    finally:
        process.kill()
        process.wait()


@pytest.mark.parametrize("lock", ["owner", "flock"])
def test_concurrent_installers_wait_for_the_lock_holder(sandbox: tuple[Path, dict[str, str]], lock: str) -> None:
    root, env = sandbox
    cache_runtime(root)
    if lock == "flock":
        if shutil.which("flock") is None:
            pytest.skip("flock is not installed")
        (root / "bin/flock").symlink_to(shutil.which("flock"))
        # One process holds the lock, so killing it releases the lock.
        held = 'exec 9>"$1.lock"; flock 9; : >"$1.held"; exec sleep 30'
        holder = subprocess.Popen(["bash", "-c", held, "_", str(root / "runtime")])
        while not (root / "runtime.held").exists():
            time.sleep(0.01)
    else:
        holder = subprocess.Popen(["sleep", "30"])
        (root / "runtime.lock.d").mkdir()
        (root / "runtime.lock.d/1").symlink_to(identity(holder.pid))
    try:
        installer = subprocess.Popen(
            [str(root / "bin/bash"), str(root / "install.sh"), str(root / "runtime"), "1.17.11"], env=env
        )
        time.sleep(0.5)
        assert installer.poll() is None
        # The waiting installer proceeds once the holder exits, however it exits.
        holder.kill()
        holder.wait()
        assert installer.wait(timeout=10) == 0
    finally:
        holder.kill()
        holder.wait()


def test_musl_bootstraps_with_apk_and_downloads_matching_binary(sandbox: tuple[Path, dict[str, str]]) -> None:
    root, env = sandbox
    (root / "bin/getconf").unlink()
    for name, script in {
        "getconf": "#!/bin/bash\nexit 1\n",
        "ldd": "#!/bin/bash\necho 'musl libc (x86_64)' >&2\nexit 1\n",
        "apk": '#!/bin/bash\necho "$*" >> "$TEST_ROOT/packages.log"\ncp "$TEST_ROOT/curl" "$TEST_ROOT/bin/curl"\n',
    }.items():
        (root / "bin" / name).write_text(script)
        (root / "bin" / name).chmod(0o755)
    result = run_installer(root, env)
    assert result.returncode == 19, result.stderr
    assert (root / "packages.log").read_text().splitlines() == ["add --no-cache curl"]
    arch = {"x86_64": "x64-baseline", "aarch64": "arm64"}[os.uname().machine]
    assert f"opencode-linux-{arch}-musl.tar.gz" in (root / "download.log").read_text()


@pytest.mark.parametrize("valid_digest", [True, False])
def test_preinstalled_binary_needs_no_download_and_checks_digest(sandbox, valid_digest):
    root, env = sandbox
    binary = root / "preinstalled-opencode"
    binary.write_text("#!/bin/bash\necho 1.17.11\n")
    binary.chmod(0o755)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest() if valid_digest else "0" * 64
    result = subprocess.run(
        [str(root / "bin/bash"), str(root / "install.sh"), str(root / "runtime"), "1.17.11", str(binary), digest],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert (result.returncode == 0) is valid_digest, result.stderr
    assert not (root / "download.log").exists()
    assert not (root / "packages.log").exists()
    if valid_digest:
        assert (root / "runtime/opencode").read_bytes() == binary.read_bytes()
    else:
        assert "digest mismatch" in result.stderr
        assert not (root / "runtime/opencode").exists()


def seed_binary(
    root: Path, env: dict[str, str], binary: Path, *, version: str = "1.17.11", digest: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(root / "bin/bash"),
            str(root / "install.sh"),
            str(root / "runtime"),
            version,
            str(binary),
            digest if digest is not None else hashlib.sha256(binary.read_bytes()).hexdigest(),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("failure", ["digest", "version", "unhealthy", "staging"])
def test_invalid_seed_preserves_existing_executable(sandbox, failure):
    root, env = sandbox
    binary = root / "preinstalled-opencode"
    binary.write_text("#!/bin/bash\necho 1.17.11\n")
    assert seed_binary(root, env, binary).returncode == 0
    target = root / "runtime/opencode"
    original, inode = target.read_bytes(), target.stat().st_ino
    # An unhealthy probe prints the right version but fails.
    binary.write_text(
        "#!/bin/bash\necho 1.17.11\nexit 7\n" if failure == "unhealthy" else "#!/bin/bash\necho 1.17.10\n"
    )
    if failure == "staging":
        # A command that fails while the copy is staged must not leave the copy behind.
        (root / "bin/chmod").unlink()
        (root / "bin/chmod").write_text("#!/bin/bash\nexit 1\n")
        (root / "bin/chmod").chmod(0o755)
    result = seed_binary(root, env, binary, digest="0" * 64 if failure == "digest" else None)
    message = {"digest": "digest mismatch", "staging": "OpenCode setup failed"}.get(failure, "version mismatch")
    assert result.returncode != 0 and message in result.stderr
    assert target.read_bytes() == original and target.stat().st_ino == inode
    assert not list(target.parent.glob(".opencode-*"))
    assert not (root / "download.log").exists() and not (root / "packages.log").exists()


@pytest.mark.skipif(shutil.which("cc") is None, reason="Native executable regression requires a C compiler")
def test_reseeding_running_executable_publishes_a_separate_inode(sandbox):
    root, env = sandbox
    source = root / "opencode.c"
    source.write_text(
        "#include <stdio.h>\n#include <string.h>\n#include <unistd.h>\n"
        "int main(int argc, char **argv) {\n"
        '  if (argc == 2 && strcmp(argv[1], "--version") == 0) { puts("1.17.11"); return 0; }\n'
        '  puts("ready"); fflush(stdout);\n'
        "  for (;;) pause();\n}\n"
    )
    binary = root / "preinstalled-opencode"
    subprocess.run([shutil.which("cc"), str(source), "-o", str(binary)], check=True, timeout=30)
    first = seed_binary(root, env, binary)
    assert first.returncode == 0, first.stderr
    target = root / "runtime/opencode"
    inode = target.stat().st_ino
    with subprocess.Popen([str(target)], stdout=subprocess.PIPE, text=True) as process:
        try:
            assert process.stdout.readline() == "ready\n"
            assert Path(f"/proc/{process.pid}/exe").stat().st_ino == inode
            second = seed_binary(root, env, binary)
            assert second.returncode == 0, second.stderr
            assert process.poll() is None
            assert Path(f"/proc/{process.pid}/exe").stat().st_ino == inode
            assert target.stat().st_ino != inode and target.read_bytes() == binary.read_bytes()
        finally:
            process.terminate()
            process.wait(timeout=10)
    assert not list(target.parent.glob(".opencode-*"))
    assert not (root / "download.log").exists() and not (root / "packages.log").exists()


@pytest.mark.parametrize("pinned", [False, True])
def test_pinned_ripgrep_replaces_the_best_effort_package_install(sandbox, pinned):
    root, env = sandbox
    (root / "bin/rg").unlink()
    (root / "runtime").mkdir()
    cached = root / "runtime/opencode"
    cached.write_text("#!/bin/bash\necho 1.17.11\n")
    cached.chmod(0o755)
    result = run_installer(root, env | ({"NG_OPENCODE_SKIP_RIPGREP": "1"} if pinned else {}))
    assert result.returncode == 0, result.stderr
    assert (root / "packages.log").exists() is not pinned
    assert ("ripgrep" in result.stderr or (root / "bin/rg").exists()) is not pinned


ARCHES = ("x64-baseline", "x64-baseline-musl", "arm64", "arm64-musl")


def opencode2_release(root: Path) -> str:
    """Serve a release archive whose `opencode` prints OpenCode 2's version line through the fake curl; return its
    SHA-256."""
    staging = root / "release"
    staging.mkdir()
    (staging / "opencode").write_text("#!/bin/bash\necho 'opencode v2.2.7'\n")
    (staging / "opencode").chmod(0o755)
    archive = root / "release.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging / "opencode", arcname="opencode")
    curl = root / "bin/curl"
    curl.write_text(
        '#!/bin/bash\necho "$*" > "$TEST_ROOT/download.log"\n'
        'while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done\ncp "$TEST_ROOT/release.tar.gz" "$out"\n'
    )
    curl.chmod(0o755)
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def install_opencode2(root: Path, env: dict[str, str], digests: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(root / "bin/bash"), str(root / "install.sh"), str(root / "runtime"), "2.2.7", "", "", "", digests],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("pinned", [True, False])
def test_an_opencode_2_download_is_kept_only_with_its_pinned_digest(sandbox, pinned):
    root, env = sandbox
    digest = opencode2_release(root)
    if not pinned:
        digest = "0" * 64
    result = install_opencode2(root, env, " ".join(f"{arch}={digest}" for arch in ARCHES))
    assert "releases/download/v2.2.7/opencode-linux-" in (root / "download.log").read_text()
    if pinned:
        assert result.returncode == 0, result.stderr
        # OpenCode 2 prints "opencode v<version>"; the installed runtime reports the requested release.
        assert subprocess.run(
            [str(root / "runtime/opencode"), "--version"], capture_output=True, text=True
        ).stdout == ("opencode v2.2.7\n")
    else:
        assert result.returncode == 1
        assert "OpenCode download digest mismatch" in result.stderr
        assert not (root / "runtime/opencode").exists()
        assert not (root / "runtime/opencode.tar.gz").exists()


def test_an_opencode_2_download_without_a_digest_for_this_platform_is_refused(sandbox):
    root, env = sandbox
    result = install_opencode2(root, env, "unknown-arch=" + "0" * 64)
    assert result.returncode == os.EX_CONFIG
    assert "No pinned SHA-256 for opencode-linux-" in result.stderr
    assert not (root / "packages.log").exists()
    assert not (root / "download.log").exists()


def test_opencode_2_version_line_is_accepted_for_cached_and_pinned_binaries(sandbox):
    root, env = sandbox
    (root / "runtime").mkdir()
    (root / "runtime/opencode").write_text("#!/bin/bash\necho 'opencode v2.2.7'\n")
    (root / "runtime/opencode").chmod(0o755)
    assert install_opencode2(root, env, "").returncode == 0
    assert not (root / "download.log").exists()
    binary = root / "pinned-opencode"
    binary.write_text("#!/bin/bash\necho 'opencode v2.2.7'\n")
    binary.chmod(0o755)
    result = seed_binary(root, env, binary, version="2.2.7")
    assert result.returncode == 0, result.stderr
    # Another release's version line is still refused.
    (root / "runtime/opencode").unlink()
    binary.write_text("#!/bin/bash\necho 'opencode v2.2.6'\n")
    assert seed_binary(root, env, binary, version="2.2.7").returncode == 1
