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
"""The real sandbox/worker.py (packaged NOOA) in the real sandbox, with a scripted policy.

Opt-in: set NOOA_TEST_WORKER_PYTHON to an interpreter with nooa, nooa_bench and nooa_cli.
Needs unprivileged user namespaces and Landlock. Paths of that interpreter outside /usr and
/opt are added as Landlock read-only paths.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming, NeMoGymResponseFunctionToolCall
from responses_api_agents.nooa_agent.config import NOOASandboxConfig
from responses_api_agents.nooa_agent.local_sandbox_runner import SandboxedNOOARunner
from responses_api_agents.nooa_agent.runner import NOOARunRequest
from responses_api_agents.nooa_agent.tests.test_gym_llm import model_response
from responses_api_agents.nooa_agent.tests.window_rl_helpers import FakeHTTPResponse


WORKER_PYTHON = os.environ.get("NOOA_TEST_WORKER_PYTHON")
pytestmark = pytest.mark.skipif(not WORKER_PYTHON, reason="set NOOA_TEST_WORKER_PYTHON")

PROBE = """
import json
import os
checks = {}
checks["cwd"] = os.getcwd()
r = await self.shell.run("pwd")
checks["shell_pwd"] = str(r.text)
r = await self.shell.run("python3 -c \\"import socket; socket.create_connection(('1.1.1.1', 443), timeout=3)\\"; echo rc=$?")
checks["internet"] = str(r.text)
r = await self.shell.run("ls EPISODES; ls STAGE; ls HIDDEN 2>&1 | head -1")
checks["visible"] = str(r.text)
await self.shell.run("printf 'id,y\\\\n1,1\\\\n2,0\\\\n' > submission/submission.csv")
r = await self.shell.run("bash VALIDATOR submission/submission.csv; echo rc=$?")
checks["validator"] = str(r.text)
r = await self.shell.run("bash SHIMPATH submission/submission.csv; echo rc=$?; echo x >> SHIMPATH; echo write_rc=$?")
checks["image_validator"] = str(r.text)
intrude = '''
import http.client, json, os
connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=10)
connection.request("POST", "/nooa/v1/call", body=json.dumps({"messages": [{"role": "user", "content": "x"}]}))
out = {"relay": connection.getresponse().status, "readable": [], "workers": 0}
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        cmdline = open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError:
        continue
    if b"worker.py" in cmdline and int(pid) != os.getpid():
        out["workers"] += 1
        try:
            open(f"/proc/{pid}/environ", "rb").read(1)
            out["readable"].append(pid)
        except OSError:
            pass
print(json.dumps(out))
'''
await self.shell.write_file("task/tmp/intrude.py", intrude)
r = await self.shell.run("python3 task/tmp/intrude.py")
checks["intrude"] = str(r.text)
await self.shell.write_file("logs/probe.json", json.dumps(checks))
print(checks)
"""


def interpreter_paths(python: str) -> list[str]:
    code = "import sys, nooa, nooa_bench, nooa_cli; print('\\n'.join([sys.base_prefix, sys.prefix, *(m.__path__[0].rsplit('/', 1)[0] for m in (nooa, nooa_bench, nooa_cli))]))"
    lines = subprocess.run([python, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    return sorted({path for path in lines if Path(path).parts[1] not in {"usr", "opt"}})


def call(index: int, name: str, arguments: dict) -> dict:
    item = NeMoGymResponseFunctionToolCall(
        id=f"fc-{index}", call_id=f"call-{index}", name=name, arguments=json.dumps(arguments)
    )
    return model_response(item, response_id=f"response-{index}")


@pytest.mark.asyncio
async def test_real_worker_in_the_sandbox(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    workspace = runs / "episodes" / "e1"
    sibling = runs / "episodes" / "other"
    stage = tmp_path / "stage"
    data = stage / "task-1"
    hidden = tmp_path / "private"
    queue = tmp_path / "queue"
    # Stands in for the image's /home/validate_submission.sh (it needs a grading server).
    image_validator = tmp_path / "image" / "validate_submission.sh"
    image_validator.parent.mkdir()
    image_validator.write_text("#!/bin/bash\ncurl -X POST -F file=@$1 http://localhost:5000/validate\n")
    for path in (
        workspace / "code",
        workspace / "submission",
        workspace / "logs",
        workspace / "task/tmp",
        sibling,
        stage / "task-2",
        hidden,
    ):
        path.mkdir(parents=True)
    data.mkdir()
    (data / "train.csv").write_text("id,x,y\n1,0,1\n")
    (data / "test.csv").write_text("id,x\n1,0\n2,1\n")
    (data / "sample_submission.csv").write_text("id,y\n1,0\n2,0\n")
    (data / "description.md").write_text("# task-1\nPredict y.")
    (hidden / "answers.csv").write_text("id,y\n")
    (workspace / "data").symlink_to(data, target_is_directory=True)
    validator = Path(__file__).parents[1] / "sandbox" / "validate_submission.sh"
    probe = PROBE
    for name, value in {
        "EPISODES": runs / "episodes",
        "STAGE": stage,
        "HIDDEN": hidden,
        "VALIDATOR": validator,
        "SHIMPATH": image_validator,
    }.items():
        probe = probe.replace(name, str(value))
    replies = [
        call(1, "execute_python", {"code": probe}),
        call(
            2,
            "return_result",
            {"result": {"solution_description": "probe", "evidence": "ran", "command_to_verify": "true"}},
        ),
    ]
    requests: list[dict] = []

    async def post(*, json: object, **_: object) -> FakeHTTPResponse:
        requests.append(json.model_dump(mode="json", exclude_none=True))
        return FakeHTTPResponse(replies[min(len(requests), len(replies)) - 1])

    client = AsyncMock()
    client.post = AsyncMock(side_effect=post)
    sandbox = NOOASandboxConfig(
        python=WORKER_PYTHON,
        landlock_read_only=interpreter_paths(WORKER_PYTHON),
        socket_dir=f"/tmp/nooa-relay-test-{os.getpid()}",
        shell_init="true",
        validator_python=sys.executable if Path(sys.executable).parts[1] in {"usr", "opt"} else "/usr/bin/python3",
        hide_paths=[str(hidden)],
        extra_env={"NOOA_VALIDATOR_ALIAS": str(image_validator)},
        gpu_queue_dir=str(queue),
        preflight_time_limit_secs=300,
        max_iterations=6,
        time_limit_secs=600,
        context_window=131072,
    )
    runner = SandboxedNOOARunner(
        sandbox=sandbox, server_client=client, model_server_name="policy", max_policy_calls=10
    )
    seed = {"workspace": str(workspace), "runs_root": str(runs), "data_dir": str(data), "stage_root": str(stage)}
    result = await runner.run(
        NOOARunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="Solve the task."),
            model_url_path="/v1/responses",
            seed=seed,
        )
    )
    logs = workspace / "logs"
    preflight = json.loads((logs / "preflight.json").read_text())
    assert preflight["returncode"] == 0, preflight
    probe_result = json.loads((logs / "probe.json").read_text())
    assert "Network is unreachable" in probe_result["internet"] and "rc=1" in probe_result["internet"]
    visible = probe_result["visible"]
    assert all(name not in visible for name in ("other", "task-2", "answers.csv")), visible
    assert visible.count("Permission denied") == 3  # episodes/, stage/ and the hidden dir
    assert "Submission is valid." in probe_result["validator"] and "rc=0" in probe_result["validator"]
    # Cells and the shell start in the workspace, as the prompt says.
    assert probe_result["cwd"] == str(workspace) and str(workspace) in probe_result["shell_pwd"]
    # The prompt's validator path runs this sandbox's validator, read-only.
    image = probe_result["image_validator"]
    assert "Submission is valid." in image and "rc=0" in image and "write_rc=0" not in image, image
    assert image_validator.read_text().startswith("#!/bin/bash\ncurl")  # unchanged outside the sandbox
    # The GPU pool's trusted record of this episode's data dir, outside the sandbox's queue view.
    key = hashlib.sha256(str(workspace.resolve()).encode()).hexdigest()[:16]
    assert (queue / "data_dirs" / key).read_text().strip() == str(data.resolve())
    assert (queue / "tasks" / key).is_dir()
    # Agent code: its call without the token is refused, and no worker process's environ is readable.
    intrude = json.loads(re.search(r'\{"relay".*?\}', probe_result["intrude"]).group())
    assert intrude["relay"] == 403 and intrude["workers"] >= 1 and intrude["readable"] == [], intrude
    assert any(gap.code == "relay_call_denied" for gap in result.episode.observations.gaps)
    assert len(requests) == 2  # only the worker's own calls reached the model
    assert result.termination_reason is None and result.return_value["stop_reason"] == "agent_finished"
    # The second request replays the first reply's exact output and the cell's output.
    second = requests[1]
    assert any(item.get("call_id") == "call-1" and item.get("type") == "function_call" for item in second["input"])
    assert any(
        item.get("call_id") == "call-1" and item.get("type") == "function_call_output" for item in second["input"]
    )
    assert not [gap for gap in result.episode.observations.gaps if gap.code == "relay_assistant_turn_unmatched"]
    assert "MLE CodeAct execution" in requests[0]["instructions"]
    assert f"Your working directory is {workspace}" in json.dumps(requests[0]["input"])
    assert (logs / "nooa-agent-state.sqlite3").is_file() and (logs / "turns_completed").read_text() == "2"
    history = [json.loads(line) for line in (logs / "submission_history.jsonl").read_text().splitlines()]
    assert [record["turn"] for record in history] == [0, 1]  # placeholder, then the agent's file


CAP_CELL_1 = """
import json
import time
started = time.monotonic()
r = await self.shell.run("sleep 60; echo done", timeout=900)
await self.shell.write_file("logs/capped.json", json.dumps([r.returncode, time.monotonic() - started, str(r.text)]))
for _ in range(30):
    await self.shell.run("bash -c 'sleep 20; touch logs/orphan_finished'", timeout=900)
"""
CAP_CELL_2 = """
for _ in range(25):
    await self.shell.run("sleep 1")
r = await self.shell.run("ls logs")
await self.shell.write_file("logs/after.txt", str(r.text))
"""


@pytest.mark.asyncio
async def test_command_cap_in_the_real_worker(tmp_path: Path) -> None:
    """max_shell_secs=3: a timeout=900 command is killed at 3 s with the cap note; the cell
    deadline (3 + 30 s) stops a cell of many commands, kills the command it cut, and the model
    is told why. The prompt states the cap."""
    runs = tmp_path / "runs"
    workspace = runs / "episodes" / "e1"
    data = tmp_path / "stage" / "task-1"
    for path in (workspace / "code", workspace / "submission", workspace / "logs", workspace / "task/tmp", data):
        path.mkdir(parents=True)
    (data / "sample_submission.csv").write_text("id,y\n1,0\n")
    (data / "description.md").write_text("# task-1\nPredict y.")
    (workspace / "data").symlink_to(data, target_is_directory=True)
    replies = [
        call(1, "execute_python", {"code": CAP_CELL_1}),
        call(2, "execute_python", {"code": CAP_CELL_2}),
        call(
            3,
            "return_result",
            {"result": {"solution_description": "cap", "evidence": "ran", "command_to_verify": "true"}},
        ),
    ]
    requests: list[dict] = []

    async def post(*, json: object, **_: object) -> FakeHTTPResponse:
        requests.append(json.model_dump(mode="json", exclude_none=True))
        return FakeHTTPResponse(replies[min(len(requests), len(replies)) - 1])

    client = AsyncMock()
    client.post = AsyncMock(side_effect=post)
    sandbox = NOOASandboxConfig(
        python=WORKER_PYTHON,
        landlock_read_only=interpreter_paths(WORKER_PYTHON),
        socket_dir=f"/tmp/nooa-relay-test-{os.getpid()}",
        shell_init="true",
        preflight=False,
        max_iterations=6,
        time_limit_secs=600,
        max_shell_secs=3,
    )
    runner = SandboxedNOOARunner(
        sandbox=sandbox, server_client=client, model_server_name="policy", max_policy_calls=10
    )
    seed = {"workspace": str(workspace), "runs_root": str(runs), "data_dir": str(data), "stage_root": str(data.parent)}
    await runner.run(
        NOOARunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="Solve the task."),
            model_url_path="/v1/responses",
            seed=seed,
        )
    )
    logs = workspace / "logs"
    returncode, seconds, text = json.loads((logs / "capped.json").read_text())
    assert returncode == 124 and seconds < 15, (returncode, seconds)
    assert "Command killed after its 3s timeout" in text and "at most 3s" in text and "done" not in text
    # The command running at the cell deadline was killed, not left to finish. (A command
    # past its own timeout is killed too, by NOOA's session reset ~7 s later.)
    after = (logs / "after.txt").read_text()
    assert "capped.json" in after and "orphan_finished" not in after
    assert len(requests) == 3
    assert "The cell was stopped at its deadline" in json.dumps(requests[1]["input"])
    assert "COMMAND TIME LIMIT" in json.dumps(requests[0]["input"])


LONG_CELL = """
print("A" * 20000 + "B" * 20000)
"""


@pytest.mark.asyncio
async def test_tool_output_cap_and_reply_cap_in_the_real_worker(tmp_path: Path) -> None:
    """A 40,000-char cell output reaches the model as its first and last 8,000 chars with a
    one-line marker. Each call asks for at most the sandbox's max_tokens, even when the
    trainer's request asks for more."""
    runs = tmp_path / "runs"
    workspace = runs / "episodes" / "e1"
    data = tmp_path / "stage" / "task-1"
    for path in (workspace / "code", workspace / "submission", workspace / "logs", workspace / "task/tmp", data):
        path.mkdir(parents=True)
    (data / "sample_submission.csv").write_text("id,y\n1,0\n")
    (data / "description.md").write_text("# task-1\nPredict y.")
    (workspace / "data").symlink_to(data, target_is_directory=True)
    replies = [
        call(1, "execute_python", {"code": LONG_CELL}),
        call(
            2,
            "return_result",
            {"result": {"solution_description": "cap", "evidence": "ran", "command_to_verify": "true"}},
        ),
    ]
    requests: list[dict] = []

    async def post(*, json: object, **_: object) -> FakeHTTPResponse:
        requests.append(json.model_dump(mode="json", exclude_none=True))
        return FakeHTTPResponse(replies[min(len(requests), len(replies)) - 1])

    client = AsyncMock()
    client.post = AsyncMock(side_effect=post)
    sandbox = NOOASandboxConfig(
        python=WORKER_PYTHON,
        landlock_read_only=interpreter_paths(WORKER_PYTHON),
        socket_dir=f"/tmp/nooa-relay-test-{os.getpid()}",
        shell_init="true",
        preflight=False,
        max_iterations=6,
        max_tokens=16384,
        time_limit_secs=600,
        context_window=262144,
    )
    runner = SandboxedNOOARunner(
        sandbox=sandbox, server_client=client, model_server_name="policy", max_policy_calls=10
    )
    seed = {"workspace": str(workspace), "runs_root": str(runs), "data_dir": str(data), "stage_root": str(data.parent)}
    await runner.run(
        NOOARunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input="Solve the task.", max_output_tokens=32768
            ),
            model_url_path="/v1/responses",
            seed=seed,
        )
    )
    assert len(requests) == 2
    assert [request["max_output_tokens"] for request in requests] == [16384, 16384]
    # The cell's output is the user message after the tool result ("status: complete").
    output = json.dumps(requests[1]["input"])
    # 40,001 chars (print adds a newline): the first 8,000 and the last 8,000 are kept.
    marker = (
        "[... 24,001 of 40,001 chars omitted (output cap 16,000 chars); "
        "to read more, write the output to a file and use grep/head/tail on it ...]"
    )
    assert marker in output and "A" * 8000 in output and "B" * 7999 in output
    assert "A" * 8001 not in output and "B" * 8000 not in output and "<truncated-output>" not in output
