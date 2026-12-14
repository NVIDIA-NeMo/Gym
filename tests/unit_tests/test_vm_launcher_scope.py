# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""vm_launcher's ssh helpers (run_in_vm, scope_prefix, kill_scope_in_vm), against a fake ssh."""

import asyncio
import os
import subprocess
from pathlib import Path

import pytest

from nemo_gym.vm_launcher import VMConnectionInfo, kill_scope_in_vm, run_in_vm, scope_prefix


INFO = VMConnectionInfo(ssh_key="/work/id", ssh_port=2222)


@pytest.fixture
def fake_ssh(tmp_path, monkeypatch) -> Path:
    """An `ssh` on PATH that records its arguments; FAKE_SSH_RC / FAKE_SSH_SLEEP set its behavior."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh = bin_dir / "ssh"
    ssh.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$FAKE_SSH_ARGS"\necho "fake ssh output"\n'
        'sleep "${FAKE_SSH_SLEEP:-0}"\nexit "${FAKE_SSH_RC:-0}"\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SSH_ARGS", str(tmp_path / "args"))
    return tmp_path / "args"


def test_scope_prefix() -> None:
    assert scope_prefix("nemo-gym-x_agent") == "systemd-run --scope --quiet --collect --unit=nemo-gym-x_agent -- "


def test_kill_runs_in_the_vm(fake_ssh) -> None:
    assert asyncio.run(kill_scope_in_vm(INFO, "nemo-gym-x_agent")) is True
    args = fake_ssh.read_text().splitlines()
    assert args[args.index("-p") + 1] == "2222" and args[args.index("-i") + 1] == "/work/id"
    assert "root@127.0.0.1" in args
    assert "nemo-gym-x_agent.scope" in args[-1] and "cgroup.kill" in args[-1]


def test_failed_kill_returns_false(fake_ssh, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_SSH_RC", "255")
    assert asyncio.run(kill_scope_in_vm(INFO, "nemo-gym-x_agent")) is False


def test_stalled_kill_returns_false(fake_ssh, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_SSH_SLEEP", "30")
    assert asyncio.run(kill_scope_in_vm(INFO, "nemo-gym-x_agent", timeout_s=0.3)) is False


@pytest.mark.parametrize("control_group", ["", "/system.slice/nemo-gym-gone.scope"])
def test_a_scope_that_already_exited_is_not_an_error(fake_ssh, tmp_path, monkeypatch, control_group) -> None:
    """The remote command itself, run here with a stand-in systemctl: unit not loaded (empty
    ControlGroup), or a scope whose cgroup disappeared between `systemctl show` and the write."""
    asyncio.run(kill_scope_in_vm(INFO, "nemo-gym-gone"))
    remote_cmd = fake_ssh.read_text().splitlines()[-1]
    systemctl = tmp_path / "bin" / "systemctl"
    systemctl.write_text(f"#!/bin/bash\necho '{control_group}'\n")
    systemctl.chmod(0o755)
    assert subprocess.run(["bash", "-c", remote_cmd], capture_output=True).returncode == 0


def _run_remote(remote_cmd: str) -> subprocess.CompletedProcess:
    """Run a command the way sshd does, `bash -c`, without the caller's proxy settings."""
    env = {"PATH": os.environ["PATH"]}
    return subprocess.run(["bash", "-c", remote_cmd], capture_output=True, text=True, env=env)


async def _remote_cmd_of_run_in_vm(command_str: str, env) -> str:
    process = await run_in_vm(INFO, command_str, env=env, stdout=subprocess.DEVNULL)
    await process.wait()
    return Path(os.environ["FAKE_SSH_ARGS"]).read_text().splitlines()[-1]


def test_env_reaches_every_command_in_the_vm(fake_ssh, tmp_path) -> None:
    """The proxies must reach apptainer, not only the `mkdir -p` the container command starts with."""
    env = {"HTTPS_PROXY": "http://user:p@ss w$rd'x@proxy:3128", "no_proxy": "localhost,10.0.0.0/8"}
    command_str = f"mkdir -p {tmp_path}/scratch && printenv HTTPS_PROXY && printenv no_proxy; exit 3"
    remote_cmd = asyncio.run(_remote_cmd_of_run_in_vm(command_str, env))
    result = _run_remote(remote_cmd)
    assert result.returncode == 3, result.stderr
    assert result.stdout.splitlines() == [env["HTTPS_PROXY"], env["no_proxy"]]
    assert (tmp_path / "scratch").is_dir()


@pytest.mark.parametrize("env", [None, {}])
def test_no_env_leaves_the_command_alone(fake_ssh, env) -> None:
    assert asyncio.run(_remote_cmd_of_run_in_vm("echo hi; exit 4", env)) == "echo hi; exit 4"
