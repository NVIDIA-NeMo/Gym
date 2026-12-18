# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime archives: the unpack steps run in a real shell, and their outcome becomes a seed refusal or a retry."""

import asyncio
import hashlib
import io
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_gym.agents.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.agents.utils.runtime_archive import UNPACKED_MARKER, runtime_archive_dir, unpack_runtime_archive


pytestmark = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("sha256sum", "tar", "gzip")),
    reason="the unpack steps need sha256sum, tar and gzip",
)

NODE = b"#!/bin/sh\necho v22.19.0\n"
CLI = b"console.log('1.5.2')\n"


class LocalSandbox:
    """Runs each command in a local shell, as a sandbox's exec does."""

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self.commands: list[str] = []
        self.env = env

    async def exec(self, command: str, *, cwd: str | None = None, timeout_s: float | None = None) -> SimpleNamespace:
        self.commands.append(command)
        done = await asyncio.to_thread(
            subprocess.run,
            ["/bin/sh", "-c", command],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
            env=self.env,
        )
        return SimpleNamespace(return_code=done.returncode, error_type=None, stdout=done.stdout, stderr=done.stderr)


def write_archive(path: Path, data: bytes | None = None, *, cli: bytes = CLI) -> str:
    """Write a runtime archive with an executable and a symbolic link, as npm lays them out, and return its SHA-256."""
    if data is None:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for name, content, mode in (
                ("node/bin/node", NODE, 0o755),
                ("pi/node_modules/pkg/cli.js", cli, 0o644),
            ):
                member = tarfile.TarInfo(name)
                member.size, member.mode = len(content), mode
                archive.addfile(member, io.BytesIO(content))
            link = tarfile.TarInfo("pi/node_modules/.bin/pi")
            link.type, link.linkname = tarfile.SYMTYPE, "../pkg/cli.js"
            archive.addfile(link)
        data = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(0o444)
    return hashlib.sha256(data).hexdigest()


async def unpack(sandbox: LocalSandbox, archive: Path, sha256: str, target: Path | str) -> None:
    await unpack_runtime_archive(sandbox, str(archive), sha256=sha256, target=str(target), timeout_s=60, harness="Pi")


async def test_unpacks_a_checked_copy_with_its_links_and_modes(tmp_path: Path) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive)
    target = tmp_path / "sandbox/runtime"
    await unpack(LocalSandbox(), archive, sha256.upper(), target)
    assert (target / "node/bin/node").read_bytes() == NODE
    assert os.access(target / "node/bin/node", os.X_OK)
    # Pi runs through npm's bin link, which an object store mount cannot keep.
    assert os.readlink(target / "pi/node_modules/.bin/pi") == "../pkg/cli.js"
    assert (target / "pi/node_modules/.bin/pi").read_bytes() == CLI
    assert (target / UNPACKED_MARKER).read_text() == f"{sha256}\n"
    # The private copy and the partial directory are gone.
    assert [path.name for path in target.parent.iterdir()] == ["runtime"]


async def test_unpacks_once_and_keeps_the_runtime_on_a_later_call(tmp_path: Path) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive)
    target = tmp_path / "sandbox/runtime"
    sandbox = LocalSandbox()
    await unpack(sandbox, archive, sha256, target)
    (target / "kept").write_text("from the first call")
    archive.unlink()
    # A second session in the same sandbox neither reads the archive again nor replaces the runtime.
    await unpack(sandbox, archive, sha256, target)
    assert (target / "kept").read_text() == "from the first call"
    assert len(sandbox.commands) == 2


async def test_a_runtime_from_another_archive_is_refused_and_kept(tmp_path: Path) -> None:
    first = tmp_path / "mount/first.tar.gz"
    second = tmp_path / "mount/second.tar.gz"
    first_sha256 = write_archive(first)
    # Another build of the same version: the version check alone cannot tell the two apart.
    second_sha256 = write_archive(second, cli=CLI + b"// another build\n")
    target = tmp_path / "sandbox/runtime"
    await unpack(LocalSandbox(), first, first_sha256, target)
    with pytest.raises(AgentSeedRejectedError, match=f"holds the runtime of another archive .SHA-256 {first_sha256}"):
        await unpack(LocalSandbox(), second, second_sha256, target)
    assert (target / "pi/node_modules/pkg/cli.js").read_bytes() == CLI
    assert [path.name for path in target.parent.iterdir()] == ["runtime"]


async def test_a_target_with_a_trailing_slash_is_the_same_directory(tmp_path: Path) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive)
    target = tmp_path / "sandbox/runtime"
    await unpack(LocalSandbox(), archive, sha256, f"{target}/")
    assert (target / "node/bin/node").read_bytes() == NODE
    assert [path.name for path in target.parent.iterdir()] == ["runtime"]
    # The root holds everything else, so it is refused before anything is copied.
    with pytest.raises(AgentSeedRejectedError, match="/ exists and was not unpacked from a runtime archive"):
        await unpack(LocalSandbox(), archive, sha256, "/")


@pytest.mark.parametrize("loser_mv", ["moves_into_the_winner", "fails"])
async def test_concurrent_unpacks_leave_one_runtime(tmp_path: Path, loser_mv: str) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive)
    target = tmp_path / "sandbox/runtime"
    # Each call waits in mv until both reach it, so both found no runtime. Then one moves its runtime into place, and
    # the other moves after it: GNU mv moves the directory into the winner's, and BusyBox mv can fail.
    shim, arrived, won = tmp_path / "bin", tmp_path / "arrived", tmp_path / "won"
    shim.mkdir()
    arrived.mkdir()
    lose = 'echo "mv: can\'t rename: Directory not empty" >&2; exit 1' if loser_mv == "fails" else ":"
    (shim / "mv").write_text(
        f'#!/bin/sh\ntouch "{arrived}/$$"\n'
        f'while [ "$(ls "{arrived}" | wc -l)" -lt 2 ]; do sleep 0.05; done\n'
        "for last; do :; done\n"
        f'if ! mkdir "{won}" 2>/dev/null; then\n'
        '    while [ ! -e "$last" ]; do sleep 0.05; done\n'
        f"    {lose}\n"
        "fi\n"
        f'exec {shutil.which("mv")} "$@"\n'
    )
    (shim / "mv").chmod(0o755)
    sandbox = LocalSandbox(env={**os.environ, "PATH": f"{shim}:{os.environ['PATH']}"})
    # Both calls succeed: the one that lost finds the runtime of its archive in place.
    await asyncio.gather(unpack(sandbox, archive, sha256, target), unpack(sandbox, archive, sha256, target))
    assert len(list(arrived.iterdir())) == 2
    # The call that lost removed its directory, from the winner's or from beside it, so one runtime is left.
    assert sorted(path.name for path in target.iterdir()) == [UNPACKED_MARKER, "node", "pi"]
    assert [path.name for path in target.parent.iterdir()] == ["runtime"]


async def test_unpacks_the_checked_copy_when_the_mount_changes_after_the_copy(tmp_path: Path) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive)
    other = tmp_path / "other/runtime.tar.gz"
    write_archive(other, cli=CLI + b"// another build\n")
    # The stand-in for cp replaces the mount file with another build right after the copy.
    shim = tmp_path / "bin"
    shim.mkdir()
    cp = shutil.which("cp")
    (shim / "cp").write_text(f'#!/bin/sh\n{cp} "$@" && {cp} -f "{other}" "{archive}"\n')
    (shim / "cp").chmod(0o755)
    sandbox = LocalSandbox(env={**os.environ, "PATH": f"{shim}:{os.environ['PATH']}"})
    target = tmp_path / "sandbox/runtime"
    await unpack(sandbox, archive, sha256, target)
    assert archive.read_bytes() == other.read_bytes()
    assert (target / "pi/node_modules/pkg/cli.js").read_bytes() == CLI


@pytest.mark.parametrize("found", ["other_bytes", "other_digest"])
async def test_another_sha256_refuses_the_seed_and_leaves_no_runtime(tmp_path: Path, found: str) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive)
    if found == "other_bytes":
        archive.chmod(0o644)
        archive.write_bytes(archive.read_bytes() + b"\0")
    else:
        sha256 = "0" * 64
    target = tmp_path / "sandbox/runtime"
    with pytest.raises(AgentSeedRejectedError, match=f"SHA-256 mismatch: expected {sha256}") as refused:
        await unpack(LocalSandbox(), archive, sha256, target)
    assert refused.value.status_code == 422
    assert list(target.parent.iterdir()) == []


async def test_a_missing_archive_stays_retryable(tmp_path: Path) -> None:
    target = tmp_path / "sandbox/runtime"
    # An object store mount can show a file late, so another attempt may find it.
    with pytest.raises(RuntimeError, match="Runtime archive .* is missing") as failed:
        await unpack(LocalSandbox(), tmp_path / "mount/runtime.tar.gz", "0" * 64, target)
    assert not isinstance(failed.value, AgentSeedRejectedError)
    assert not target.exists()


async def test_an_archive_tar_cannot_read_refuses_the_seed(tmp_path: Path) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive, b"not a gzip stream")
    target = tmp_path / "sandbox/runtime"
    # The SHA-256 matches, so every retry would read the same bytes.
    with pytest.raises(AgentSeedRejectedError, match="not in gzip format"):
        await unpack(LocalSandbox(), archive, sha256, target)
    assert list(target.parent.iterdir()) == []


async def test_a_failed_unpack_of_a_readable_archive_stays_retryable(tmp_path: Path) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive)
    target = tmp_path / "sandbox/runtime"
    # tar can list the archive but fails to unpack it, as when the disk is full.
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "tar").write_text(f'#!/bin/sh\n[ "$1" = -x ] && exit 2\nexec {shutil.which("tar")} "$@"\n')
    (shim / "tar").chmod(0o755)
    sandbox = LocalSandbox(env={**os.environ, "PATH": f"{shim}:{os.environ['PATH']}"})
    with pytest.raises(RuntimeError, match="could not unpack its runtime archive") as failed:
        await unpack(sandbox, archive, sha256, target)
    assert not isinstance(failed.value, AgentSeedRejectedError)
    assert list(target.parent.iterdir()) == []


async def test_a_directory_it_did_not_unpack_is_refused_and_kept(tmp_path: Path) -> None:
    archive = tmp_path / "mount/runtime.tar.gz"
    sha256 = write_archive(archive)
    target = tmp_path / "sandbox/runtime"
    target.mkdir(parents=True)
    (target / "owned").write_text("by the image")
    with pytest.raises(AgentSeedRejectedError, match="exists and was not unpacked from a runtime archive"):
        await unpack(LocalSandbox(), archive, sha256, target)
    assert [path.name for path in target.iterdir()] == ["owned"]


async def test_a_transport_failure_stays_retryable() -> None:
    sandbox = SimpleNamespace(
        exec=lambda *args, **kwargs: asyncio.sleep(
            0, SimpleNamespace(return_code=None, error_type="timeout", stdout="", stderr="")
        )
    )
    with pytest.raises(RuntimeError, match="error_type=timeout") as failed:
        await unpack_runtime_archive(
            sandbox, "/mnt/runtime.tar.gz", sha256="0" * 64, target="/tmp/runtime", timeout_s=1, harness="Codex"
        )
    assert not isinstance(failed.value, AgentSeedRejectedError)


def test_the_default_directory_is_named_after_the_sha256() -> None:
    sha256 = "ABCDEF0123456789" + "0" * 48
    assert runtime_archive_dir("pi", sha256=sha256) == "/tmp/nemo-gym-pi-runtime-abcdef0123456789"
