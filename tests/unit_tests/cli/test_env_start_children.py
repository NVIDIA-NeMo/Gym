# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import psutil
import pytest


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux child subreaping")


def _run_cli(mode: str, pid_file: Path) -> None:
    from omegaconf import OmegaConf

    from nemo_gym.cli import env

    def start(*_) -> None:
        # The launcher exits immediately. Its child leaves the server's process group.
        launcher = """
import subprocess
child = subprocess.Popen(["sleep", "60"], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(child.pid)
"""
        pid = subprocess.check_output([sys.executable, "-c", launcher], text=True, timeout=5)
        pid_file.write_text(pid)
        if mode == "startup failure":
            raise ValueError("server failed to start")

    def run_forever() -> None:
        if mode == "SIGTERM":
            os.kill(os.getpid(), signal.SIGTERM)

    with (
        patch.object(env, "get_global_config_dict", return_value=OmegaConf.create({})),
        patch.object(env, "ServerSupervisor") as supervisor,
    ):
        supervisor.return_value.start.side_effect = start
        supervisor.return_value.run_forever.side_effect = run_forever
        env.run()


@pytest.mark.parametrize(("mode", "status"), [("normal", 0), ("startup failure", 1), ("SIGTERM", 143)])
def test_env_start_reaps_detached_child(tmp_path, mode, status):
    pid_file = tmp_path / "orphan"
    with subprocess.Popen(["sleep", "60"]) as bystander:
        try:
            cli = subprocess.run(
                [sys.executable, __file__, mode, str(pid_file)], capture_output=True, text=True, timeout=45
            )
            assert cli.returncode == status, cli.stderr
            if mode == "startup failure":
                assert "ValueError: server failed to start" in cli.stderr
            assert not psutil.pid_exists(int(pid_file.read_text()))
            assert bystander.poll() is None
        finally:
            bystander.kill()


def test_env_start_reports_cleanup_timeout_with_config_error(monkeypatch, capsys):
    from nemo_gym.cli import env
    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.utils import child_processes

    monkeypatch.setattr(child_processes.psutil, "Process", lambda: Mock(pid=42, children=lambda: []))
    monkeypatch.setattr(child_processes, "_reap_children", Mock(side_effect=TimeoutError("reap deadline expired")))
    monkeypatch.setattr(env, "get_global_config_dict", Mock(side_effect=ConfigError("invalid server configuration")))

    with pytest.raises(SystemExit) as stopped:
        env.run()

    assert stopped.value.code == 1
    output = capsys.readouterr()
    assert "Error: invalid server configuration" in output.out
    assert "Child teardown also failed: reap deadline expired" in output.err


if __name__ == "__main__":
    _run_cli(sys.argv[1], Path(sys.argv[2]))
