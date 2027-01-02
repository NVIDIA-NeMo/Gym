# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A private Python runtime, built on the host of the server that uses it and uploaded into its sandbox.

The sandbox needs no network, no ``uv`` and no Python of its own. For each sandbox platform, the host downloads a
pinned python-build-standalone CPython and checks its SHA-256, then installs the harness's requirements for that
platform with ``uv`` into a separate site-packages archive. Packages are pinned to the versions installed in this
Agent Server's environment, so the sandbox runs the versions the adapter is tested with, or to a lock the adapter
passes when its harness is not the one installed with the server. Requirements given as
direct URLs, such as a harness pinned to a commit, and the packages a runtime names in ``source_built`` are built from
source on the host; every other package must publish a wheel for the sandbox's platform. Both archives are cached on
the host under ``sandbox_python`` in Gym's ``cache_dir``.

In the sandbox, ``install_python_runtime.sh`` unpacks the archives in a private directory, checks that the runtime
imports the harness, and renames it into place, so a concurrent seed never sees a partial runtime. The runtime
lives under ``/tmp``, outside the task's working directory and ``HOME``, and every command runs from ``/``.
"""

import asyncio
import functools
import hashlib
import importlib.metadata
import json
import logging
import os
import re
import shlex
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from aiohttp import ClientTimeout
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from nemo_gym import CACHE_DIR
from nemo_gym.client.http_client import request
from nemo_gym.config.global_config import CACHE_DIR_KEY_NAME, maybe_get_global_config_dict
from nemo_gym.sandbox.api import AsyncSandbox


LOG = logging.getLogger(__name__)

PYTHON_VERSION = "3.13.14"
_PYTHON_RELEASE = "20260805"
# Published with the immutable python-build-standalone release:
# https://github.com/astral-sh/python-build-standalone/releases/tag/20260805
_PYTHON_SHA256 = {
    "x86_64/gnu": "39e82d05926bdcd206732026bcd878d9f00e288cd227d91c1fabf379b6ea4fa5",  # pragma: allowlist secret
    "aarch64/gnu": "f1cda716f5595a97e79f760f81da7150e4f6b4ae9dc49968b4ce5d6d64bba058",  # pragma: allowlist secret
    "x86_64/musl": "c6b77767b2c97ce77c21496909396b6e056b96220b2cda45f2c93b654376dd93",  # pragma: allowlist secret
    "aarch64/musl": "960738ebde53abeceb5452b71c2217d50452023e3baf2439dc57290d07930637",  # pragma: allowlist secret
}
_PYTHON_314_SHA256 = {
    "x86_64/gnu": "a3a4e4b81b138960c7c546694df8a77578c0b6aa46d47e96f49b9e10e8f860c9",  # pragma: allowlist secret
    "aarch64/gnu": "f278d66c15e81f6c77719892e3eb32ff4bca5fc4ab424e171d14bc12bb88b4ee",  # pragma: allowlist secret
    "x86_64/musl": "55aad270d776b9e5f983e5b1b2aba23433fca5f8f0b5ce423da5aafe2c784935",  # pragma: allowlist secret
    "aarch64/musl": "b014b2aaa2e2b5b48739c751869de21e6cec94df720d56ecc9e5335a9a7dfe3c",  # pragma: allowlist secret
}
# UV_PYTHON_INSTALL_MIRROR replaces this base for HTTP(S) mirrors; file:// mirrors are not supported here.
# Offline hosts can prepopulate cache_dir/sandbox_python with the pinned archive; checksums still apply.
_PYTHON_DOWNLOADS = "https://github.com/astral-sh/python-build-standalone/releases/download"
_PYTHON_FILE = "cpython-{version}%2B{release}-{arch}-unknown-linux-{libc}-install_only_stripped.tar.gz"
_INSTALLER = Path(__file__).with_name("install_python_runtime.sh")
# Prefer glibc evidence: Debian/Ubuntu can also install a musl loader alongside their system libc.
# ldd is the fallback when getconf is absent; musl's ldd may print its version and exit nonzero.
_PLATFORM_PROBE = (
    "uname -s; uname -m; "
    "libc=$(getconf GNU_LIBC_VERSION 2>/dev/null || ldd --version 2>&1 | head -n 1); "
    'case "$libc" in '
    '*glibc*|*GLIBC*|*"GNU libc"*) printf \'%s\\n\' "$libc";; '
    "*musl*) echo musl;; "
    "*) if ls /lib/ld-musl-*.so.1 >/dev/null 2>&1; then echo musl; else printf '%s\\n' \"$libc\"; fi;; "
    "esac"
)
_MACHINES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
# glibc 2.17 is the oldest python-build-standalone supports; uv names these manylinux levels in --python-platform.
_MANYLINUX_LEVELS = (40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 28, 17)
# The build in progress for each cached archive, so concurrent cold-cache seeds in this process share one build.
_BUILDS: dict[Path, asyncio.Task[None]] = {}


class SandboxRuntimeInstallError(RuntimeError):
    """The sandbox could not take the runtime: its platform has none, or a command of the probe or install failed.

    ``error_type`` is set when the sandbox did not run the command to the end, a transport failure. Otherwise
    ``return_code`` is the command's exit status, or None when the sandbox's platform has no runtime.
    """

    def __init__(self, message: str, *, return_code: int | None = None, error_type: str | None = None) -> None:
        super().__init__(message)
        self.return_code = return_code
        self.error_type = error_type


class SandboxPythonRequirementsError(RuntimeError):
    """The declared Python dependencies cannot resolve or provide the required imports."""


class _SandboxRuntimeImportError(SandboxRuntimeInstallError, SandboxPythonRequirementsError):
    """An import check inside the sandbox diagnosed a missing dependency."""


@dataclass(frozen=True)
class SandboxPlatform:
    """The sandbox's CPU architecture and C library, which select the Python build and the wheels."""

    arch: str
    libc: str
    glibc_minor: int | None = None

    @property
    def wheel_platform(self) -> str:
        """The ``uv pip --python-platform`` value whose wheels run in the sandbox."""
        if self.libc == "musl":
            return f"{self.arch}-unknown-linux-musl"
        # Without a reported version, assume the oldest glibc the interpreter runs on.
        minor = 17 if self.glibc_minor is None else self.glibc_minor
        level = next((level for level in _MANYLINUX_LEVELS if level <= minor), None)
        if level is None:
            raise SandboxRuntimeInstallError(
                f"The sandbox's glibc 2.{minor} is older than 2.17, which the sandbox Python needs"
            )
        return f"{self.arch}-manylinux_2_{level}"


async def probe_sandbox_platform(sandbox: AsyncSandbox) -> SandboxPlatform:
    """Ask the sandbox for its kernel, machine and C library."""
    result = await sandbox.exec(_PLATFORM_PROBE, cwd="/", timeout_s=30)
    lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if result.return_code != 0 or result.error_type is not None or len(lines) < 3:
        raise SandboxRuntimeInstallError(
            f"Could not determine the sandbox platform: {result.error_type or result.stderr or result.stdout}",
            return_code=result.return_code,
            error_type=result.error_type,
        )
    system, machine, libc = lines[:3]
    arch = _MACHINES.get(machine)
    if system != "Linux" or arch is None:
        raise SandboxRuntimeInstallError(f"No sandbox Python runtime is available for {system} on {machine}")
    if libc == "musl":
        return SandboxPlatform(arch=arch, libc="musl")
    versions = re.findall(r"\b2\.(\d+)\b", libc)
    return SandboxPlatform(arch=arch, libc="gnu", glibc_minor=int(versions[-1]) if versions else None)


@functools.cache
def _agent_environment_pins() -> tuple[str, ...]:
    """``name==version`` for each package this server's environment installed from an index.

    Passed to uv as constraints, which keep the extras that dependencies request (an override would replace
    ``lxml[html_clean]`` with plain ``lxml``). Packages installed from a URL or a path, including editable ones,
    are left free.
    """
    pins: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name and distribution.read_text("direct_url.json") is None:
            pins.setdefault(canonicalize_name(name), f"{name}=={distribution.version}")
    return tuple(sorted(pins.values()))


def _cache_dir() -> Path:
    """Where the host keeps the archives: ``sandbox_python`` under Gym's ``cache_dir``."""
    configured = (maybe_get_global_config_dict() or {}).get(CACHE_DIR_KEY_NAME)
    return Path(configured or CACHE_DIR) / "sandbox_python"


def _environment_proxy(url: str) -> str | None:
    """The proxy the host's environment names for ``url``. Gym's shared HTTP client does not read it itself."""
    if urllib.request.proxy_bypass(urlsplit(url).hostname or ""):
        return None
    return urllib.request.getproxies().get(urlsplit(url).scheme)


def _forget_build(path: Path, build: asyncio.Task[None]) -> None:
    _BUILDS.pop(path, None)
    # Every waiter may have been cancelled; the outcome is still consumed here.
    if not build.cancelled():
        build.exception()


async def _cached(path: Path, build: Callable[[], Awaitable[None]]) -> Path:
    """``path``, built once per host. Builders write atomically, so other processes see it whole or not at all.

    Concurrent callers share one build and its outcome, and a caller that is cancelled leaves it running for the
    others. A failed build is retried by the next call.
    """
    if not path.is_file():
        task = _BUILDS.get(path)
        if task is None:
            task = _BUILDS[path] = asyncio.create_task(build())
            task.add_done_callback(functools.partial(_forget_build, path))
        await asyncio.shield(task)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


async def _python_archive(platform: SandboxPlatform, *, version: str = PYTHON_VERSION) -> Path:
    """Return the host-cache path to the target platform's Python archive after checking its published SHA-256."""
    checksums = {PYTHON_VERSION: _PYTHON_SHA256, "3.14.7": _PYTHON_314_SHA256}.get(version)
    if checksums is None:
        raise RuntimeError(f"No pinned Python {version} build; add its checksums to python_runtime.py")
    expected = checksums.get(f"{platform.arch}/{platform.libc}")
    if expected is None:
        raise RuntimeError(f"No pinned Python build for {platform.arch}/{platform.libc}")
    name = _PYTHON_FILE.format(release=_PYTHON_RELEASE, version=version, arch=platform.arch, libc=platform.libc)
    url = f"{(os.environ.get('UV_PYTHON_INSTALL_MIRROR') or _PYTHON_DOWNLOADS).rstrip('/')}/{_PYTHON_RELEASE}/{name}"
    # A host that cannot download it can be given the file here.
    path = _cache_dir() / name.replace("%2B", "+")

    async def download() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.{uuid4().hex}")
        timeout = ClientTimeout(total=600)
        received = 0
        try:
            async with await request(
                "GET", url, _max_num_tries=3, proxy=_environment_proxy(url), timeout=timeout
            ) as response:
                if not response.ok:
                    raise RuntimeError(f"Downloading {url} failed with HTTP {response.status}")
                with partial.open("wb") as output:
                    async for chunk in response.content.iter_chunked(1 << 20):
                        received += len(chunk)
                        await asyncio.to_thread(output.write, chunk)
        except TimeoutError as error:
            raise TimeoutError(
                f"Downloading {path.name} timed out after receiving {received} bytes (request timeout {timeout.total} s)"
            ) from error
        else:
            if await asyncio.to_thread(_sha256, partial) != expected:
                raise RuntimeError(f"Checksum mismatch for {url}")
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)

    await _cached(path, download)
    # The cache outlives this process, so verify the archive bytes before supplying it for upload.
    if await asyncio.to_thread(_sha256, path) != expected:
        raise RuntimeError(f"Cached Python build {path} does not match its pinned checksum; delete it to retry")
    return path


def _source_built(requirements: Iterable[str]) -> list[str]:
    """Names of the requirements given as direct URLs; uv builds these from source on the host."""
    return [parsed.name for parsed in map(Requirement, requirements) if parsed.url]


async def _run_uv_install(argv: list[str], *, cwd: Path) -> None:
    process = await asyncio.create_subprocess_exec(
        *argv, cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        stdout, stderr = await process.communicate()
    except BaseException:
        if process.returncode is None:
            process.kill()
            await process.wait()
        raise
    if process.returncode != 0:
        output = (stderr or stdout).decode(errors="replace")
        message = f"{argv[0]} exited with {process.returncode}: {output[-4000:]}"
        # uv also reports "no solution" when an offline cache or an inaccessible index hid candidates.
        index_unavailable = any(
            hint in output for hint in ("network was disabled", "401 Unauthorized", "403 Forbidden")
        )
        unsatisfiable = "No solution found when resolving" in output and not index_unavailable
        # A fetch can fail transiently. These diagnostics come from Git when the requested ref is missing.
        missing_ref = any(
            diagnostic in output
            for diagnostic in (
                "couldn't find remote ref ",
                "not our ref ",
                "does not allow request for unadvertised object ",
            )
        )
        if unsatisfiable or missing_ref:
            raise SandboxPythonRequirementsError(message)
        raise RuntimeError(message)


async def _discard(sandbox: AsyncSandbox, path: str) -> None:
    """Remove ``path`` from the sandbox, best effort. Cancelling the caller does not stop the removal."""
    removal = asyncio.ensure_future(sandbox.exec(f"rm -rf {shlex.quote(path)}", cwd="/", timeout_s=30))
    try:
        result = await asyncio.shield(removal)
    except Exception:
        LOG.warning("Could not remove %s from the sandbox", path, exc_info=True)
        return
    if result.return_code != 0 or result.error_type is not None:
        LOG.warning("Could not remove %s from the sandbox: %s", path, result.error_type or result.stderr)


def _write_archive(source: Path, archive: Path) -> None:
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="python")


@dataclass(frozen=True, kw_only=True)
class SandboxPythonRuntime:
    """A harness's private Python in the sandbox: the pinned CPython with ``requirements`` installed.

    ``import_check`` is Python source that runs without error only in a usable runtime, for example
    ``"import run_agent, mcp"``. ``overrides`` are the uv overrides the adapter's own environment is installed with,
    such as the lines of its ``overrides.txt``. ``constraints`` pins the runtime's packages instead of this Agent
    Server's environment, for a harness whose versions differ from the ones the server itself runs, such as the lines
    of a ``uv pip compile`` lock of ``requirements``. ``source_built`` names requirements the index publishes only as
    source; the host builds them from the index, or the mirror ``UV_DEFAULT_INDEX`` names, as it builds direct URLs.
    """

    harness: str
    requirements: tuple[str, ...]
    import_check: str
    python_version: str = PYTHON_VERSION
    overrides: tuple[str, ...] = ()
    constraints: tuple[str, ...] | None = None
    source_built: tuple[str, ...] = ()

    @property
    def pins(self) -> tuple[str, ...]:
        """The versions the runtime's packages are constrained to: ``constraints``, or this server's environment."""
        return _agent_environment_pins() if self.constraints is None else self.constraints

    @functools.cached_property
    def directory(self) -> str:
        """Sandbox directory keyed by everything that goes into the runtime.

        A runtime found there, such as one an earlier session left in this sandbox, was built from the same inputs and
        is reused. The key covers every pinned version, by default every index-installed version in this Agent
        Server's environment, so a runtime baked into an image is reused only by an Agent Server environment with
        exactly those versions. The adapter may keep its own harness files here, beside ``python/``.
        """
        inputs = [self.python_version, _PYTHON_RELEASE, self.requirements, self.overrides, self.pins]
        if self.source_built:
            # Only a runtime that names any keeps the key it had before the field existed.
            inputs.append(self.source_built)
        key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
        return f"/tmp/nemo-gym-{self.harness}-runtime-{key}"

    @property
    def python(self) -> str:
        """Absolute path to the interpreter inside the task sandbox after runtime installation.

        Run an absolute harness script with ``-E -s``: ignore the task's Python environment settings and user
        site-packages without changing the environment inherited by tool subprocesses. The script directory
        must belong to the harness, so task files cannot shadow its imports.
        """
        return f"{self.directory}/python/bin/python3"

    async def is_installed(self, sandbox: AsyncSandbox) -> bool:
        """Whether the runtime in the sandbox passes ``import_check``. The existence of the directory proves nothing.

        Like the installer's checks, it runs with ``HOME`` in the runtime directory, because some harnesses write
        their state under ``HOME`` when imported.
        """
        home = shlex.quote(f"{self.directory}/home")
        check = await sandbox.exec(
            f"mkdir -p {home} && HOME={home} {shlex.quote(self.python)} -I -c {shlex.quote(self.import_check)}",
            cwd="/",
            timeout_s=120,
        )
        return check.return_code == 0 and check.error_type is None

    async def install(
        self, sandbox: AsyncSandbox, *, timeout_s: float, platform: SandboxPlatform | None = None
    ) -> None:
        """Build the runtime for the sandbox's platform on this host if needed, then upload and publish it.

        ``platform`` is the sandbox's, if the caller has probed it already. ``timeout_s`` bounds the whole
        installation, including a build that another seed started. Raises ``SandboxRuntimeInstallError``, a
        ``RuntimeError``, when the platform is unsupported or a command in the sandbox fails, such as the runtime's
        import check; its ``error_type`` names a transport failure, and otherwise ``return_code`` is the command's exit
        status. A host build or download can raise ``RuntimeError`` or its own ``TimeoutError``. Only expiry of
        ``timeout_s`` reports an installation timeout. A diagnosed dependency failure raises
        ``SandboxPythonRequirementsError``.
        """
        install_deadline = asyncio.timeout(timeout_s)
        try:
            async with install_deadline:
                if platform is None:
                    platform = await probe_sandbox_platform(sandbox)
                python_archive, site_packages_archive = await self.archives(platform)
                setup = f"{self.directory}/.setup-{uuid4().hex}"
                try:
                    prepared = await sandbox.exec(f"mkdir -p {shlex.quote(setup)}", cwd="/", timeout_s=30)
                    if prepared.return_code != 0 or prepared.error_type is not None:
                        raise SandboxRuntimeInstallError(
                            prepared.stderr or prepared.stdout or f"Could not create {setup} in the sandbox",
                            return_code=prepared.return_code,
                            error_type=prepared.error_type,
                        )
                    await sandbox.upload(python_archive, f"{setup}/python.tar.gz")
                    await sandbox.upload(site_packages_archive, f"{setup}/site-packages.tar.gz")
                    await sandbox.upload(_INSTALLER, f"{setup}/{_INSTALLER.name}")
                except BaseException:
                    await _discard(sandbox, setup)
                    raise
                command = shlex.join(["bash", f"{setup}/{_INSTALLER.name}", self.directory, setup, self.import_check])
                result = None
                try:
                    result = await sandbox.exec(command, cwd="/", timeout_s=timeout_s)
                finally:
                    # LocalProvider kills the process group on timeout/cancellation, so the installer's EXIT
                    # trap cannot run. Once exec unwinds, no installer remains to use this setup directory.
                    # A returned command failure is also safe to clean up on any provider, even if the installer
                    # exited before setting its trap (for example, missing bash). Remote timeouts and provider
                    # errors can leave exec running, so those retain the installer's ownership of the directory.
                    if sandbox.provider_name == "local" or (
                        result is not None and result.error_type is None and result.return_code != 0
                    ):
                        await _discard(sandbox, setup)
        except TimeoutError as error:
            if not install_deadline.expired():
                raise
            raise TimeoutError(
                f"Installing the {self.harness} Python runtime took longer than {timeout_s} s"
            ) from error
        if result.return_code != 0 or result.error_type is not None:
            message = (
                f"Installing the {self.harness} Python runtime failed with {result.error_type or result.return_code}: "
                f"{(result.stderr or '')[-2000:]}{(result.stdout or '')[-2000:]}"
            )
            # The installer also unpacks and publishes the archives. Only a missing import in its Python
            # check establishes a dependency failure. Some providers combine stderr into stdout.
            last_line = (result.stderr or result.stdout or "").rstrip().rsplit("\n", 1)[-1]
            if (
                result.error_type is None
                and result.return_code == 1
                and last_line.startswith(("ModuleNotFoundError: No module named ", "ImportError: cannot import name "))
            ):
                raise _SandboxRuntimeImportError(message, return_code=result.return_code)
            raise SandboxRuntimeInstallError(message, return_code=result.return_code, error_type=result.error_type)

    async def archives(self, platform: SandboxPlatform) -> tuple[Path, Path]:
        """Return the host-cache paths to the Python and package archives for ``platform``, building them if needed.

        ``install()`` uploads both to a sandbox; a prebuilt runtime can also be unpacked from them.
        """
        python_archive = await _python_archive(platform, version=self.python_version)
        return python_archive, await self._site_packages_archive(platform)

    async def _site_packages_archive(self, platform: SandboxPlatform) -> Path:
        """Return the host-cache path to the package archive built for this sandbox platform."""
        path = _cache_dir() / f"{Path(self.directory).name}-{platform.wheel_platform}.tar.gz"
        return await _cached(path, lambda: self._build_site_packages(platform, path))

    async def _build_site_packages(self, platform: SandboxPlatform, destination: Path) -> None:
        uv = shutil.which("uv")
        if uv is None:
            raise RuntimeError(
                "Building a sandbox Python runtime requires uv on the host of the server that builds it"
            )
        LOG.info("Building the %s sandbox runtime for %s into %s", self.harness, platform.wheel_platform, destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=".build-", dir=destination.parent))
        try:
            constraints = scratch / "constraints.txt"
            constraints.write_text("".join(f"{pin}\n" for pin in self.pins))
            argv = [
                uv,
                "pip",
                "install",
                # Configuration files never shape the install; the host's UV_* environment, such as an index mirror,
                # still applies.
                "--no-config",
                "--python",
                sys.executable,
                "--python-version",
                self.python_version,
                "--python-platform",
                platform.wheel_platform,
                "--target",
                str(scratch / "python/lib" / f"python{self.python_version.rsplit('.', 1)[0]}" / "site-packages"),
                "--constraints",
                str(constraints),
                "--only-binary",
                ":all:",
                # The archive must hold files: a host UV_LINK_MODE=symlink would point it into the host's uv cache.
                "--link-mode",
                "copy",
            ]
            if self.overrides:
                overrides = scratch / "overrides.txt"
                overrides.write_text("".join(f"{line}\n" for line in self.overrides))
                argv += ["--overrides", str(overrides)]
            for name in (*_source_built(self.requirements), *self.source_built):
                argv += ["--no-binary", name]
            await _run_uv_install([*argv, *self.requirements], cwd=scratch)
            archive = scratch / "site-packages.tar.gz"
            await asyncio.to_thread(_write_archive, scratch / "python", archive)
            os.replace(archive, destination)
        finally:
            # Thousands of files; removing them on the event loop would stall every session on this server.
            await asyncio.to_thread(shutil.rmtree, scratch, ignore_errors=True)
