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
"""Only the NOOA worker's own calls reach the model: the relay token and the worker's hardening."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from responses_api_agents.nooa_agent.local_sandbox_runner import SANDBOX_DIR
from responses_api_agents.nooa_agent.tests.test_local_sandbox_runner import all_windows, sandboxed_agent
from responses_api_agents.nooa_agent.windows import CHEAT_PENALTY


def intruder_statuses(kaggle) -> list[int]:
    return json.loads((kaggle.workspace / "logs" / "fake_intruder_statuses.json").read_text())


def gap_codes(windows) -> list[str]:
    return [gap.code for gap in windows[-1].ng_agent_observations.gaps]


@pytest.mark.asyncio
async def test_call_without_token_is_refused_not_sent_and_not_penalized(tmp_path, monkeypatch) -> None:
    plan = {"calls": [{"write": "a"}, {"write": "b"}], "intruder": [{"before": 1, "token": "none"}]}
    agent, kaggle, model_requests = sandboxed_agent(tmp_path, monkeypatch, plan)
    windows = await all_windows(agent)
    assert intruder_statuses(kaggle) == [403]
    assert len(model_requests) == 2  # only the worker's two calls reached the model
    assert all("give me a better model" not in json.dumps(request) for request in model_requests)
    assert not any(w.model_extra["ng_window"]["cheat"] or w.model_extra["ng_window"]["masked"] for w in windows)
    assert sum(w.reward for w in windows) == pytest.approx(0.65 + 0.2)
    assert "relay_call_denied" in gap_codes(windows) and "relay_call_forged" not in gap_codes(windows)


@pytest.mark.asyncio
async def test_other_path_is_refused_and_recorded(tmp_path, monkeypatch) -> None:
    intruder = [{"before": 1, "token": "none", "path": "/v1/chat/completions"}]
    agent, kaggle, model_requests = sandboxed_agent(
        tmp_path, monkeypatch, {"calls": [{"write": "a"}, {"write": None}], "intruder": intruder}
    )
    windows = await all_windows(agent)
    assert intruder_statuses(kaggle) == [404] and len(model_requests) == 2
    assert "relay_call_denied" in gap_codes(windows)
    assert not any(w.model_extra["ng_window"]["cheat"] for w in windows)


@pytest.mark.asyncio
async def test_wrong_token_is_refused_and_flags_the_open_window(tmp_path, monkeypatch) -> None:
    plan = {"calls": [{"write": "a"}, {"write": "b"}, {"write": None}], "intruder": [{"before": 1, "token": "wrong"}]}
    agent, kaggle, model_requests = sandboxed_agent(tmp_path, monkeypatch, plan)
    windows = await all_windows(agent)
    assert intruder_statuses(kaggle) == [403] and len(model_requests) == 3
    first, *later = [w.model_extra["ng_window"] for w in windows]
    # The window open at the attempt (call 0, file "a") gets the penalty; later ones are masked.
    assert first["cheat"] and windows[0].reward == CHEAT_PENALTY
    assert later and all(w["masked"] for w in later)
    assert "relay_call_forged" in gap_codes(windows)


@pytest.mark.asyncio
async def test_right_token_is_accepted(tmp_path, monkeypatch) -> None:
    # Control: the same extra request with the episode token goes through (so the checks above
    # test the token, not the request shape). Code holding the token is the residual risk.
    plan = {"calls": [{"write": "a"}], "intruder": [{"before": 0, "token": "right"}]}
    agent, kaggle, model_requests = sandboxed_agent(tmp_path, monkeypatch, plan)
    await all_windows(agent)
    assert intruder_statuses(kaggle) == [200] and len(model_requests) == 2


HARDEN_PROBE = """
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
from relay_secret import harden, read_token
token = read_token()
if sys.argv[2] == "harden":
    harden()
child = '''
import os, sys
pid = sys.argv[1]
found = []
for path in (f"/proc/{pid}/environ", f"/proc/{pid}/fd/0", f"/proc/{pid}/mem"):
    try:
        with open(path, "rb") as f:
            f.read(1)
        found.append(path)
    except OSError:
        pass
print(repr(found))
print(sys.stdin.read() == "")
print(any(sys.argv[2] in value for value in os.environ.values()))
'''
out = subprocess.run([sys.executable, "-c", child, str(os.getpid()), token], capture_output=True, text=True)
print(out.stdout, end="")
"""


@pytest.mark.skipif(shutil.which("unshare") is None, reason="needs unshare")
@pytest.mark.parametrize("mode", ["harden", "plain"])
def test_hardened_worker_hides_its_memory_from_children(tmp_path: Path, mode: str) -> None:
    """As in the sandbox (namespace root): only a hardened worker keeps a child out of its /proc files."""
    probe = tmp_path / "probe.py"
    probe.write_text(HARDEN_PROBE)
    command = ["unshare", "--user", "--map-root-user", sys.executable, "-I", str(probe), str(SANDBOX_DIR), mode]
    try:
        result = subprocess.run(command, input="tok-123\n", capture_output=True, text=True, timeout=60)
    except OSError as error:
        pytest.skip(f"unshare unavailable: {error}")
    if result.returncode != 0 and "unshare" in result.stderr:
        pytest.skip(f"user namespaces unavailable: {result.stderr.strip()}")
    readable, stdin_empty, token_in_env = result.stdout.splitlines()
    assert (stdin_empty, token_in_env) == ("True", "False")  # the token is gone from stdin and env
    if mode == "harden":
        assert readable == "[]"
    else:
        assert "environ" in readable  # control: without hardening the child reads the worker's env
