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
"""What the container shows of the host: workdir on the scratch, host name, user, shell prompt."""

import asyncio
import logging
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from responses_api_agents.harbor_agent.custom_envs.singularity import singularity
from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import (
    _CONTAINER_HOME,
    _CONTAINER_HOSTNAME,
    _CONTAINER_USER,
    _HOST_PATH_ENV_VARS,
    _IMAGE_PROBE_CACHE,
    _PROMPT_ENV_VARS,
    _SHELL_PROFILE,
    SingularityEnvironment,
    _group_file,
    _passwd_file,
    _resolve_dockerfile_workdir,
    _rmtree_writable,
    _shell_rc,
)


def _exec_env(tmp_path: Path, workdir: str, scratch_workdir: bool, fakeroot: bool = False) -> SimpleNamespace:
    """The attributes _singularity_exec_args reads, for a container that is never started."""
    trial = tmp_path / "trial"
    env = SimpleNamespace(
        environment_dir=tmp_path / "environment",
        trial_paths=SimpleNamespace(verifier_dir=trial / "verifier", agent_dir=trial / "agent"),
        _staging_dir=tmp_path / "staging",
        _identity_dir=tmp_path / "identity",
        _singularity_no_mount=None,
        _scratch_dir=tmp_path / "scratch" / "base" / "singularity_scratch_x",
        _scratch_workdir=scratch_workdir,
        _fakeroot=fakeroot,
        _workdir=workdir,
    )
    env._container_home = SingularityEnvironment._container_home.fget(env)
    env._workdir_on_scratch = SingularityEnvironment._workdir_on_scratch.fget(env)
    return env


def _scratch_paths(args: list[str]) -> list[str]:
    """The container paths given to --scratch."""
    return [args[i + 1] for i, a in enumerate(args) if a == "--scratch"]


class TestScratchWorkdir:
    def test_workdir_on_scratch(self, tmp_path: Path) -> None:
        env = _exec_env(tmp_path, "/app", scratch_workdir=True)
        args = SingularityEnvironment._singularity_exec_args(env)
        assert _scratch_paths(args) == ["/tmp", _CONTAINER_HOME, "/app"]
        assert args[args.index("-W") + 1] == str(env._scratch_dir)

    def test_new_scratch_dir_replaces_the_old_one(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """The old scratch is removed in a thread; the new one is made in the base, created if missing."""
        in_thread = []

        async def fake_to_thread(func, *args):
            in_thread.append(func)
            return func(*args)

        monkeypatch.setattr(singularity.asyncio, "to_thread", fake_to_thread)
        old = tmp_path / "old"
        (old / "app").mkdir(parents=True)
        env = SimpleNamespace(_scratch_dir=old, _scratch_base=str(tmp_path / "scratch" / "base"))
        env._remove_scratch_dir = lambda: SingularityEnvironment._remove_scratch_dir(env)
        asyncio.run(SingularityEnvironment._new_scratch_dir(env))
        assert in_thread == [env._remove_scratch_dir]
        assert not old.exists()
        assert env._scratch_dir.parent == tmp_path / "scratch" / "base"
        assert env._scratch_dir.is_dir() and not any(env._scratch_dir.iterdir())

    def test_off_by_default_in_overlay(self, tmp_path: Path) -> None:
        args = SingularityEnvironment._singularity_exec_args(_exec_env(tmp_path, "/app", scratch_workdir=False))
        assert "/app" not in _scratch_paths(args)

    @pytest.mark.parametrize("workdir", ["/", "/tmp", "/tmp/work", "/root", "/root/project"])
    def test_root_or_already_on_scratch(self, tmp_path: Path, workdir: str) -> None:
        env = _exec_env(tmp_path, workdir, scratch_workdir=True, fakeroot=True)
        assert _scratch_paths(SingularityEnvironment._singularity_exec_args(env)) == ["/tmp", "/root"]

    def test_workdir_under_neutral_home(self, tmp_path: Path) -> None:
        env = _exec_env(tmp_path, f"{_CONTAINER_HOME}/project", scratch_workdir=True)
        assert _scratch_paths(SingularityEnvironment._singularity_exec_args(env)) == ["/tmp", _CONTAINER_HOME]


def _binds(args: list[str]) -> dict[str, str]:
    """Container path -> host path of the -B options."""
    pairs = [args[i + 1].split(":") for i, a in enumerate(args) if a == "-B"]
    return {p[1]: p[0] for p in pairs}


class TestIdentity:
    def test_without_fakeroot_hostname_hosts_passwd_group(self, tmp_path: Path) -> None:
        args = SingularityEnvironment._singularity_exec_args(_exec_env(tmp_path, "/app", scratch_workdir=True))
        assert args[args.index("--hostname") + 1] == _CONTAINER_HOSTNAME
        binds = _binds(args)
        for name in ("hosts", "passwd", "group"):
            # Not from the staging directory: mounted writable at /staging, it would let the
            # agent change them.
            assert binds[f"/etc/{name}"] == str(tmp_path / "identity" / name)
        assert all(a.endswith(":ro") for i, a in enumerate(args) if i and args[i - 1] == "-B" and "/etc/" in a)

    def test_fakeroot_keeps_image_passwd(self, tmp_path: Path) -> None:
        args = SingularityEnvironment._singularity_exec_args(_exec_env(tmp_path, "/app", True, fakeroot=True))
        assert args[args.index("--hostname") + 1] == _CONTAINER_HOSTNAME
        assert "/etc/hosts" in _binds(args)
        assert "/etc/passwd" not in _binds(args) and "/etc/group" not in _binds(args)
        # Root in the container cannot remount the read-only binds.
        assert args[args.index("--drop-caps") + 1] == "CAP_SYS_ADMIN"

    def test_no_drop_caps_without_fakeroot(self, tmp_path: Path) -> None:
        args = SingularityEnvironment._singularity_exec_args(_exec_env(tmp_path, "/app", True))
        assert "--fakeroot" not in args and "--drop-caps" not in args

    def test_isolated_path_adds_no_second_hostname(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """--hostname comes from _singularity_exec_args, shared with the non-isolated path."""
        seen = {"calls": []}

        async def fake_exec(*cmd, **kwargs):
            seen["cmd"] = list(cmd)
            raise RuntimeError("not started")

        async def new_scratch_dir():
            seen["calls"].append("new scratch")

        monkeypatch.setattr(singularity.asyncio, "create_subprocess_exec", fake_exec)
        with tempfile.TemporaryDirectory(prefix="hbt-", dir="/tmp") as d:
            env = SimpleNamespace(
                _socket_base=d,
                task_env_config=SimpleNamespace(allow_internet=False),
                logger=logging.getLogger("test"),
                _new_scratch_dir=new_scratch_dir,
                _singularity_exec_args=lambda: seen["calls"].append("args") or ["--hostname", _CONTAINER_HOSTNAME],
                _sif_path=Path("image.sif"),
                _bootstrap_cmd=lambda server_args: ["bootstrap", *server_args],
            )
            with pytest.raises(RuntimeError, match="not started"):
                asyncio.run(SingularityEnvironment._start_isolated_server(env))
        assert seen["cmd"].count("--hostname") == 1
        assert "/etc/hosts" not in " ".join(seen["cmd"])
        # The options use a scratch made for this attempt.
        assert seen["calls"] == ["new scratch", "args"]

    def test_tcp_path_makes_new_scratch_per_attempt(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Each attempt of the shared-network path gets a new scratch before its options are built."""
        calls = []

        async def new_scratch_dir():
            calls.append("new scratch")

        async def fake_exec(*cmd, **kwargs):
            raise RuntimeError("not started")

        monkeypatch.setattr(singularity.asyncio, "create_subprocess_exec", fake_exec)

        def mkdtemp(prefix):
            (tmp_path / prefix).mkdir()
            return str(tmp_path / prefix)

        monkeypatch.setattr(singularity.tempfile, "mkdtemp", mkdtemp)
        env = SimpleNamespace(
            _fakeroot=False,
            _image_passwd="www-data:x:33:33::/var/www:/usr/sbin/nologin\n",
            _image_group="",
            _network_isolation=False,
            _new_scratch_dir=new_scratch_dir,
            _reserve_port=lambda: (SimpleNamespace(close=lambda: None), 1),
            _singularity_exec_args=lambda: calls.append("args") or [],
            _sif_path=Path("image.sif"),
            _bootstrap_cmd=lambda server_args: ["bootstrap", *server_args],
            logger=logging.getLogger("test"),
        )
        with pytest.raises(RuntimeError, match="not started"):
            asyncio.run(SingularityEnvironment._start_server(env))
        assert calls == ["new scratch", "args"]
        # The /etc files are written outside the staging directory (see _identity_args), with the
        # image's accounts.
        assert env._identity_dir == tmp_path / "singularity_identity_"
        assert {p.name for p in env._identity_dir.iterdir()} == {"hosts", "passwd", "group"}
        assert "www-data" in (env._identity_dir / "passwd").read_text()
        assert not {"hosts", "passwd", "group"} & {p.name for p in (tmp_path / "singularity_staging_").iterdir()}

    def test_passwd_and_group_files(self) -> None:
        passwd = {line.split(":")[0]: line.split(":") for line in _passwd_file(1234, 5678).splitlines()}
        assert passwd[_CONTAINER_USER] == [_CONTAINER_USER, "x", "1234", "5678", "", _CONTAINER_HOME, "/bin/bash"]
        assert passwd["root"][2] == "0"
        group = {line.split(":")[0]: line.split(":") for line in _group_file(5678).splitlines()}
        assert group[_CONTAINER_USER][2] == "5678"
        assert group["root"][2] == "0"

    def test_image_accounts_kept_host_entries_dropped(self) -> None:
        """The image's users and groups stay; the host user's entries Singularity adds do not."""
        image_passwd = (
            "root:x:0:0:root:/root:/bin/sh\n"
            "www-data:x:33:33:www-data:/var/www:/usr/sbin/nologin\n"
            "user:x:1000:1000::/home/user:/bin/sh\n"
            "jdoe:x:1234:5678:J Doe:/cluster/home/jdoe:/bin/bash\n"
        )
        passwd = _passwd_file(1234, 5678, image_passwd)
        names = [line.split(":")[0] for line in passwd.splitlines()]
        assert names == ["nobody", "root", "www-data", _CONTAINER_USER]
        assert "root:x:0:0:root:/root:/bin/sh" in passwd and "jdoe" not in passwd
        image_group = "root:x:0:\nwww-data:x:33:\nPROJECT_A:x:42:jdoe\njdoe:x:5678:\n"
        group = {line.split(":")[0]: line.split(":") for line in _group_file(5678, [42], image_group).splitlines()}
        assert set(group) == {"root", "nogroup", "www-data", _CONTAINER_USER, "group42"}
        assert group[_CONTAINER_USER][2] == "5678"

    def test_supplementary_groups_get_neutral_names(self) -> None:
        """Every gid of the host user has a name, so `groups` prints no "cannot find name" errors."""
        group = {line.split(":")[0]: line.split(":") for line in _group_file(5678, [5678, 0, 42, 7]).splitlines()}
        assert set(group) == {"root", "nogroup", _CONTAINER_USER, "group7", "group42"}
        assert group["group42"] == ["group42", "x", "42", _CONTAINER_USER]


# What Singularity exports into the container (SingularityPRO 4.3, Apptainer): before the first
# prompt, PROMPT_COMMAND overwrites the PS1 of ~/.bashrc.
_SINGULARITY_PROMPT_ENV = {"PROMPT_COMMAND": 'PS1="Singularity> "; unset PROMPT_COMMAND', "PS1": "Singularity> "}


def _prompt_seen(home: Path, shell_args: list[str], bootstrap_unset: bool = True) -> str:
    """The PS1 an interactive shell has after its first prompt, started as tmux does in the container.

    The commands come on stdin, so the shell prints its prompts and runs PROMPT_COMMAND as in a
    tmux pane (`bash -c` would run neither). The outer shell is the bootstrap's unset.
    """
    unset = f"unset {' '.join(_HOST_PATH_ENV_VARS + _PROMPT_ENV_VARS)}; " if bootstrap_unset else ""
    r = subprocess.run(
        ["bash", "-c", f"{unset}exec bash {' '.join(shell_args)}"],
        input='printf "[%s]" "$PS1"\nexit\n',
        env={"HOME": str(home), "PATH": "/usr/bin:/bin", "TERM": "dumb", **_SINGULARITY_PROMPT_ENV},
        capture_output=True,
        text=True,
        timeout=30,
    )
    return r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("shell_args", [["--login", "-i"], ["-i"]], ids=["login", "interactive"])
@pytest.mark.parametrize(("fakeroot", "user"), [(False, _CONTAINER_USER), (True, "root")], ids=["user", "fakeroot"])
def test_prompt_from_startup_files(tmp_path: Path, shell_args: list[str], fakeroot: bool, user: str) -> None:
    """With the files bootstrap copies into $HOME and its unset, the shells show <user>@sandbox."""
    (tmp_path / ".bashrc").write_text(_shell_rc(fakeroot))
    (tmp_path / ".bash_profile").write_text(_SHELL_PROFILE)
    assert _prompt_seen(tmp_path, shell_args) == f"[{user}@{_CONTAINER_HOSTNAME}:\\w\\$ ]"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_singularity_prompt_command_wins_without_unset(tmp_path: Path) -> None:
    """Control: without the bootstrap's unset, Singularity's PROMPT_COMMAND replaces our prompt."""
    (tmp_path / ".bashrc").write_text(_shell_rc(False))
    (tmp_path / ".bash_profile").write_text(_SHELL_PROFILE)
    assert _prompt_seen(tmp_path, ["--login", "-i"], bootstrap_unset=False) == "[Singularity> ]"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_login_shell_still_reads_profile(tmp_path: Path) -> None:
    """What an installer appends to ~/.profile reaches the login shell, and the prompt stays ours."""
    (tmp_path / ".bashrc").write_text(_shell_rc(False))
    (tmp_path / ".bash_profile").write_text(_SHELL_PROFILE)
    (tmp_path / ".profile").write_text("export FROM_PROFILE=1\nPS1='other$ '\n")
    r = subprocess.run(
        ["bash", "--login", "-i", "-c", 'printf "%s|%s" "$FROM_PROFILE" "$PS1"'],
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "TERM": "dumb"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.stdout == "1|user@sandbox:\\w\\$ "


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_bootstrap_removes_host_paths() -> None:
    """The variables Singularity sets with host paths are gone after the bootstrap's unset."""
    host = {v: "/leonardo_scratch/host/path" for v in _HOST_PATH_ENV_VARS}
    r = subprocess.run(
        ["bash", "-c", f"unset {' '.join(_HOST_PATH_ENV_VARS)}; env"],
        env={"PATH": "/usr/bin:/bin", "SINGULARITY_NAME": "image.sif", **host},
        capture_output=True,
        text=True,
        timeout=30,
    )
    names = {line.split("=", 1)[0] for line in r.stdout.splitlines()}
    assert not names & set(_HOST_PATH_ENV_VARS)
    assert "SINGULARITY_NAME=image.sif" in r.stdout
    assert set(_HOST_PATH_ENV_VARS) >= {"SINGULARITY_BIND", "SINGULARITY_CONTAINER"}


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_rmtree_writable_removes_read_only_dirs(tmp_path: Path) -> None:
    """Directories made read-only (chmod 555) or unreadable (000) are removed with their contents."""
    scratch = tmp_path / "singularity_scratch_x"
    (scratch / "app" / "ro").mkdir(parents=True)
    (scratch / "app" / "ro" / "out.txt").write_text("x")
    (scratch / "app" / "closed").mkdir()
    (scratch / "app" / "closed" / "f").write_text("y")
    (scratch / "app" / "ro").chmod(stat.S_IRUSR | stat.S_IXUSR)
    (scratch / "app" / "closed").chmod(0)
    _rmtree_writable(scratch)
    assert not scratch.exists()


class TestDockerfileWorkdir:
    @pytest.mark.parametrize(
        ("dockerfile", "expected"),
        [
            ("FROM x\nWORKDIR /app\n", "/app"),
            ("FROM x\nWORKDIR /app/\n", "/app"),
            ("FROM x\nWORKDIR app\n", "/app"),
            ("FROM x\nWORKDIR /srv\nWORKDIR app\n", "/srv/app"),
            ("FROM x\nWORKDIR /srv\nWORKDIR ../app\n", "/app"),
            ('FROM x\nWORKDIR "/app"\n', "/app"),
            ("FROM x AS build\nWORKDIR /build\nFROM y\nWORKDIR app\n", "/app"),
            ("FROM x AS build\nWORKDIR /build\nFROM y\nRUN true\n", None),
            ("FROM x\nworkdir /lower\n", "/lower"),
            ("FROM x\n", None),
        ],
    )
    def test_resolved(self, tmp_path: Path, dockerfile: str, expected: str | None) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text(dockerfile)
        assert _resolve_dockerfile_workdir(path) == expected

    @pytest.mark.parametrize("value", ["$APP_HOME", "${HOME}/app"])
    def test_variable_falls_back_to_app(self, tmp_path: Path, value: str) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text(f"FROM x\nWORKDIR {value}\n")
        with pytest.raises(ValueError, match="variable"):
            _resolve_dockerfile_workdir(path)
        env = SimpleNamespace(_workdir_override=None, _dockerfile_path=path, logger=logging.getLogger("test"))
        assert SingularityEnvironment._resolve_workdir(env) == "/app"

    @pytest.mark.parametrize(("override", "expected"), [("/work/", "/work"), ("work", "/work"), (" /w ", "/w")])
    def test_override_is_absolute(self, tmp_path: Path, override: str, expected: str) -> None:
        env = SimpleNamespace(_workdir_override=override, _dockerfile_path=tmp_path / "none")
        assert SingularityEnvironment._resolve_workdir(env) == expected

    def test_no_dockerfile(self, tmp_path: Path) -> None:
        env = SimpleNamespace(_workdir_override=None, _dockerfile_path=tmp_path / "none")
        assert SingularityEnvironment._resolve_workdir(env) == "/app"


class TestInspectImage:
    """What start() reads from the image: its accounts, and whether --scratch hides its workdir."""

    @staticmethod
    def _env(probe, scratch_workdir: bool = True, fakeroot: bool = False) -> SimpleNamespace:
        env = SimpleNamespace(
            _sif_path=Path("image.sif"),
            _workdir="/app",
            _workdir_on_scratch=scratch_workdir,
            _fakeroot=fakeroot,
            _image_passwd="",
            _image_group="",
            logger=logging.getLogger("test"),
            probes=0,
        )

        async def fake_probe():
            env.probes += 1
            await asyncio.sleep(0)
            if isinstance(probe, BaseException):
                raise probe
            return probe

        env._probe_image = fake_probe
        return env

    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        _IMAGE_PROBE_CACHE.clear()
        yield
        _IMAGE_PROBE_CACHE.clear()

    def test_accounts_read_once_per_image(self) -> None:
        first, second = self._env(("passwd", "group", "")), self._env(("x", "y", ""))
        for env in (first, second):
            asyncio.run(SingularityEnvironment._inspect_image(env))
        assert (first.probes, second.probes) == (1, 0)
        assert (second._image_passwd, second._image_group) == ("passwd", "group")

    def test_image_with_files_in_workdir_fails(self) -> None:
        with pytest.raises(RuntimeError, match=r"/app/.venv.*singularity_scratch_workdir"):
            asyncio.run(SingularityEnvironment._inspect_image(self._env(("p", "g", "/app/.venv"))))

    def test_files_in_workdir_allowed_when_it_stays_in_overlay(self) -> None:
        env = self._env(("p", "g", "/app/.venv"), scratch_workdir=False)
        asyncio.run(SingularityEnvironment._inspect_image(env))
        assert env._image_passwd == "p"

    def test_nothing_to_read_with_fakeroot_and_workdir_in_overlay(self) -> None:
        env = self._env(("p", "g", ""), scratch_workdir=False, fakeroot=True)
        asyncio.run(SingularityEnvironment._inspect_image(env))
        assert env.probes == 0

    def test_failed_probe_warns_and_is_retried(self, caplog: pytest.LogCaptureFixture) -> None:
        env = self._env(RuntimeError("FATAL: image not found"))
        with caplog.at_level(logging.WARNING):
            asyncio.run(SingularityEnvironment._inspect_image(env))
        assert "Could not read" in caplog.text and "FATAL" in caplog.text
        assert env._image_passwd == "" and not _IMAGE_PROBE_CACHE

    def test_cancelled_probe_leaves_no_cache(self) -> None:
        """A probe cancelled with its job (e.g. at the /run deadline) does not break later trials."""
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(SingularityEnvironment._inspect_image(self._env(asyncio.CancelledError())))
        assert not _IMAGE_PROBE_CACHE
        env = self._env(("passwd", "group", ""))
        asyncio.run(SingularityEnvironment._inspect_image(env))
        assert env.probes == 1 and env._image_passwd == "passwd"

    def test_probe_output_parsed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """_probe_image splits the output of its one `singularity exec` into the three parts."""
        out = f"root:x:0:0::/root:/bin/sh\n{singularity._PROBE_SEPARATOR}\nroot:x:0:\n{singularity._PROBE_SEPARATOR}\n/app/x\n"

        async def fake_exec(*cmd, **kwargs):
            assert cmd[:2] == ("singularity", "exec") and "image.sif" in cmd
            return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(out.encode(), b"")))

        monkeypatch.setattr(singularity.asyncio, "create_subprocess_exec", fake_exec)
        env = SimpleNamespace(_sif_path=Path("image.sif"), _workdir="/app")
        result = asyncio.run(SingularityEnvironment._probe_image(env))
        assert result == ("root:x:0:0::/root:/bin/sh\n", "root:x:0:\n", "/app/x")
