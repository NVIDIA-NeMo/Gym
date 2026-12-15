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
"""[CUSTOM] The exec server runs every command, hides its process name, and needs a PID namespace."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from responses_api_agents.harbor_agent.custom_envs.singularity import server
from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import SingularityEnvironment


@pytest.mark.parametrize(
    "text", ["executor.shutdown(wait=True)", "pkill -f app.py", "kill $SRV", "rm -rf /var/lib/x", "halt"]
)
def test_exec_does_not_filter_commands(text: str, tmp_path: Path) -> None:
    # cat only prints the text: none of these commands is executed.
    result = server.exec_command(server.CommandRequest(command=f"cat <<'EOF'\n{text}\nEOF", cwd=str(tmp_path)))
    assert result.return_code == 0
    assert (result.stdout or "").strip() == text


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc")
def test_process_name_does_not_match_python_or_app() -> None:
    code = (
        "import server; server._hide_process_name();"
        "print(open('/proc/self/comm').read().strip());"
        "print(open('/proc/self/cmdline').read().strip(chr(0)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(server.__file__).parent, capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["sandbox-init", "sandbox-init"]


def _check_namespace(stdout: str | None) -> None:
    async def fake_exec(command: str) -> SimpleNamespace:
        return SimpleNamespace(stdout=stdout, stderr=None, return_code=0)

    asyncio.run(SingularityEnvironment._check_pid_namespace(SimpleNamespace(exec=fake_exec)))


def test_own_pid_namespace_is_accepted() -> None:
    _check_namespace("pid:[1]\n")


@pytest.mark.parametrize("stdout", [None, "", "host"])
def test_shared_or_unreadable_pid_namespace_is_refused(stdout: str | None) -> None:
    if stdout == "host":
        stdout = os.readlink("/proc/self/ns/pid")
    with pytest.raises(RuntimeError, match="PID namespace"):
        _check_namespace(stdout)
