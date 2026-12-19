# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from unittest.mock import Mock

import pytest

from nemo_gym.utils import child_processes


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux child subreaping")


def test_existing_child_is_left_running():
    with subprocess.Popen(["sleep", "60"]) as child:
        try:
            with child_processes.reap_cli_children():
                assert child.poll() is None
            assert child.poll() is None
        finally:
            child.kill()


@pytest.mark.parametrize("startup_failed", [False, True])
def test_cleanup_failure_preserves_cli_error(monkeypatch, startup_failed):
    def timeout(_):
        raise TimeoutError("reap deadline expired")

    monkeypatch.setattr(child_processes.psutil, "Process", lambda: Mock(pid=42, children=lambda: []))
    monkeypatch.setattr(child_processes, "_reap_children", timeout)
    with pytest.raises(ValueError if startup_failed else TimeoutError) as raised:
        with child_processes.reap_cli_children():
            if startup_failed:
                raise ValueError("startup failed")
    if startup_failed:
        assert str(raised.value) == "startup failed"
        assert any("reap deadline expired" in note for note in raised.value.__notes__)
    else:
        assert str(raised.value) == "reap deadline expired"


def test_reaping_uses_one_budget_for_successive_children(monkeypatch):
    # One generation exits after 1.5 seconds. Its child remains uninterruptible.
    elapsed = 0.0
    parent, orphan = Mock(), Mock()
    owner = Mock()
    owner.children.side_effect = lambda: [parent if elapsed == 0 else orphan]

    def wait(children, timeout):
        nonlocal elapsed
        elapsed += min(1.5, timeout)
        assert elapsed <= 2.0, "a new generation received a fresh timeout"

    monkeypatch.setattr(child_processes, "monotonic", lambda: elapsed)
    monkeypatch.setattr(child_processes.psutil, "wait_procs", wait)
    with pytest.raises(TimeoutError):
        child_processes._reap_children(owner)
    assert elapsed == 2.0
