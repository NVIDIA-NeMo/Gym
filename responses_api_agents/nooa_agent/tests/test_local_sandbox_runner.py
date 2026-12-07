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
"""Sandboxed episodes: a real worker process, the relay on a Unix socket, windows through /run."""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from nemo_gym.artifacts import NG_FAILURE_CLASS_KEY
from nemo_gym.core import NeMoGymResponseFunctionToolCall
from responses_api_agents.nooa_agent.app import NOOA_TERMINATION_REASON_KEY, NOOAAgent
from responses_api_agents.nooa_agent.config import NOOASandboxConfig
from responses_api_agents.nooa_agent.cpu_slots import CpuPinningConfig, acquire_cpu_slot
from responses_api_agents.nooa_agent.local_sandbox_runner import SANDBOX_DIR, SandboxedNOOARunner
from responses_api_agents.nooa_agent.tests.test_gym_llm import model_response
from responses_api_agents.nooa_agent.tests.window_rl_helpers import (
    FakeHTTPResponse,
    body,
    config,
    request,
    server_client,
)


FAKE_WORKER = Path(__file__).with_name("fake_sandbox_worker.py")


class FakeKaggle:
    """Seeds a real workspace and grades the real file: q = GRADES[file text]."""

    GRADES = {"a": 0.5, "b": 0.9}

    def __init__(self, root: Path) -> None:
        self.root = root
        self.workspace = root / "episodes" / "e1"

    def file(self) -> Path:
        return self.workspace / "submission" / "submission.csv"

    def respond(self, url_path: str) -> FakeHTTPResponse:
        if url_path == "/seed_session":
            for name in ("code", "submission", "logs", "task/tmp"):
                (self.workspace / name).mkdir(parents=True, exist_ok=True)
            return FakeHTTPResponse({"workspace": str(self.workspace), "runs_root": str(self.root)})
        text = self.file().read_text() if self.file().is_file() else None
        digest = None if text is None else hashlib.sha256(text.encode()).hexdigest()
        if url_path == "/submission_hash":
            return FakeHTTPResponse({"hash": digest})
        return FakeHTTPResponse({"hash": digest, "status": "credit", "q": self.GRADES[text], "reason": ""})


def sandboxed_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: dict,
    *,
    hang_on_call: int | None = None,
    sandbox: dict | None = None,
    **overrides: Any,
) -> tuple[NOOAAgent, FakeKaggle, list[dict]]:
    kaggle = FakeKaggle(tmp_path / "runs")
    model_requests: list[dict] = []

    async def post(*, server_name: str, url_path: str, json: Any = None, **_: Any) -> FakeHTTPResponse:
        if server_name == "resources":
            return kaggle.respond(url_path)
        model_requests.append(json.model_dump(mode="json", exclude_none=True))
        call = len(model_requests)
        if hang_on_call is not None and call >= hang_on_call:
            await asyncio.Event().wait()
        output = NeMoGymResponseFunctionToolCall(
            id=f"fc-{call}", call_id=f"call-{call}", name="execute_python", arguments='{"code":"pass"}'
        )
        return FakeHTTPResponse(model_response(output, response_id=f"response-{call}"))

    client = server_client()
    object.__setattr__(client, "post", AsyncMock(side_effect=post))
    monkeypatch.setattr(SandboxedNOOARunner, "command", lambda self, seed: [sys.executable, str(FAKE_WORKER)])
    sandbox_config = {
        "python": sys.executable,
        "isolate": False,
        "preflight": False,
        "socket_dir": str(tmp_path / "sock"),
        "stop_grace_secs": 1,
        "extra_env": {"FAKE_PLAN": json.dumps(plan)},
    } | (sandbox or {})
    nooa = {"execution_mode": "sandboxed", "sandbox": sandbox_config}
    agent = NOOAAgent(config=config(window_rl=True, nooa=nooa, **overrides), server_client=client)
    return agent, kaggle, model_requests


async def all_windows(agent: NOOAAgent, episode_id: str = "ep") -> list[Any]:
    windows, after = [], 0
    while True:
        result = await agent.run(request(), body(episode_id=episode_id, after=after))
        windows.append(result)
        if result.model_extra["ng_window"]["final"]:
            return windows
        after += 1


@pytest.mark.asyncio
async def test_worker_episode_gives_windows_and_replays_exact_model_output(tmp_path, monkeypatch) -> None:
    plan = {"calls": [{"write": "a"}, {"write": "b"}, {"write": None}]}
    agent, kaggle, model_requests = sandboxed_agent(tmp_path, monkeypatch, plan)

    windows = await all_windows(agent)

    rewards = [w.reward for w in windows]
    assert rewards == pytest.approx([0.45, 0.4, 0.0])
    assert [w.model_extra["terminal_response_id"] for w in windows] == ["response-1", "response-2", "response-3"]
    final = windows[-1]
    assert NG_FAILURE_CLASS_KEY not in final.model_extra
    assert final.model_extra[NOOA_TERMINATION_REASON_KEY] == "completed"
    # The echoed turn was replaced by the stored Gym output (function_call item with its id).
    third = model_requests[2]["input"]
    assert {"call-1", "call-2"} <= {item.get("call_id") for item in third if item.get("type") == "function_call"}
    assert [item["output"] for item in third if item.get("type") == "function_call_output"] == ["ok", "ok"]
    assert third[0] == {"role": "user", "content": "task", "type": "message"}  # parts joined; system -> instructions
    assert model_requests[0]["instructions"] == "sys" and model_requests[0]["max_output_tokens"] == 64
    assert "extra" not in model_requests[0]
    # The worker got a clean environment with the episode paths.
    env = json.loads((kaggle.workspace / "logs" / "fake_env.json").read_text())
    assert env["SUBMISSION_DIR"] == str(kaggle.workspace / "submission") and env["NOOA_APPEND_ONLY_HISTORY"] == "1"
    assert env["NOOA_RUNS_ROOT"] == str(kaggle.root) and env["CUDA_VISIBLE_DEVICES"] == "-1"


@pytest.mark.asyncio
async def test_unmatched_echo_is_sent_as_chat_fields_and_recorded(tmp_path, monkeypatch) -> None:
    agent, _kaggle, model_requests = sandboxed_agent(
        tmp_path, monkeypatch, {"calls": [{"write": "a"}], "untagged": True}
    )
    windows = await all_windows(agent)
    assert {"role": "assistant", "content": "free text", "type": "message"} in model_requests[0]["input"]
    gaps = windows[-1].ng_agent_observations.gaps
    assert any(gap.code == "relay_assistant_turn_unmatched" for gap in gaps)


@pytest.mark.asyncio
async def test_model_call_timeout_retries_then_ends_graded(tmp_path, monkeypatch) -> None:
    sandbox = {"model_call_timeout_secs": 0.3, "model_call_retries": 1}
    plan = {"calls": [{"write": "a"}, {"write": "b"}], "sleep": 30}
    agent, kaggle, model_requests = sandboxed_agent(tmp_path, monkeypatch, plan, hang_on_call=2, sandbox=sandbox)

    windows = await all_windows(agent)

    assert len(model_requests) == 3  # call 2 and its one retry
    final = windows[-1]
    assert final.model_extra[NOOA_TERMINATION_REASON_KEY] == "model_call_timeout"
    assert NG_FAILURE_CLASS_KEY not in final.model_extra
    assert not final.model_extra["ng_window"]["masked"]
    assert sum(w.reward for w in windows) == pytest.approx(0.25 + 0.2)  # file "a" graded, kept
    assert not (kaggle.workspace / "logs" / "nooa-result.json").exists()  # the worker was stopped


@pytest.mark.asyncio
async def test_policy_budget_ends_the_episode_graded(tmp_path, monkeypatch) -> None:
    plan = {"calls": [{"write": "a"}, {"write": None}, {"write": None}], "sleep": 30}
    agent, _kaggle, _requests = sandboxed_agent(tmp_path, monkeypatch, plan, max_policy_calls=2)
    windows = await all_windows(agent)
    assert windows[-1].model_extra[NOOA_TERMINATION_REASON_KEY] == "policy_budget_exceeded"
    assert sum(w.reward for w in windows) == pytest.approx(0.45)


@pytest.mark.asyncio
async def test_failure_before_the_first_call_is_masked(tmp_path, monkeypatch) -> None:
    agent, _kaggle, model_requests = sandboxed_agent(tmp_path, monkeypatch, {"exit": 3, "calls": []})
    windows = await all_windows(agent)
    window = windows[-1].model_extra["ng_window"]
    assert (len(windows), window["masked"], window["last_call_id"]) == (1, True, None)
    assert windows[-1].model_extra[NOOA_TERMINATION_REASON_KEY] == "infra_error"
    assert "leak preflight failed" in windows[-1].model_extra["nooa_termination_error"]
    assert model_requests == []


@pytest.mark.asyncio
async def test_worker_exit_after_calls_is_graded_not_masked(tmp_path, monkeypatch) -> None:
    agent, _kaggle, _requests = sandboxed_agent(tmp_path, monkeypatch, {"calls": [{"write": "a"}], "result": False})
    windows = await all_windows(agent)
    assert windows[-1].model_extra[NOOA_TERMINATION_REASON_KEY] == "worker_exited"
    assert not any(w.model_extra["ng_window"]["masked"] for w in windows)
    assert sum(w.reward for w in windows) == pytest.approx(0.45)


@pytest.mark.asyncio
async def test_episode_timeout_stops_the_worker(tmp_path, monkeypatch) -> None:
    plan = {"calls": [{"write": "a"}], "sleep": 60}
    agent, kaggle, _requests = sandboxed_agent(tmp_path, monkeypatch, plan, window_episode_timeout_secs=3)
    windows = await all_windows(agent)
    assert windows[-1].model_extra[NOOA_TERMINATION_REASON_KEY] == "run_timeout"
    assert sum(w.reward for w in windows) == pytest.approx(0.45)
    with pytest.raises(ProcessLookupError):  # the worker was stopped before grading
        os.kill(int((kaggle.workspace / "logs" / "fake_pid").read_text()), 0)
    assert not (kaggle.workspace / "logs" / "nooa-result.json").exists()


@pytest.mark.asyncio
async def test_each_episode_holds_a_cpu_slot_until_its_worker_is_stopped(tmp_path, monkeypatch) -> None:
    pinning = {"cpus_per_episode": 1, "lock_dir": str(tmp_path / "cpu-locks")}
    agent, kaggle, _ = sandboxed_agent(
        tmp_path, monkeypatch, {"calls": [{"write": "a"}]}, sandbox={"cpu_pinning": pinning}
    )
    first_cpu = str(min(os.sched_getaffinity(0)))

    await all_windows(agent)

    env = json.loads((kaggle.workspace / "logs" / "fake_env.json").read_text())
    assert env["NOOA_CPU_LIST"] == first_cpu
    # Released when the episode ended: the next episode gets the same slot.
    slot = acquire_cpu_slot(CpuPinningConfig(**pinning))
    assert slot.cpu_list == first_cpu
    slot.release()


def test_isolated_command_and_environment(monkeypatch) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "secret")
    sandbox = NOOASandboxConfig(python="/opt/nooa-venv/bin/python", gpu_queue_dir="/q", hide_paths=["/private"])
    runner = SandboxedNOOARunner(
        sandbox=sandbox, server_client=None, model_server_name="policy", max_policy_calls=5, hide_paths=["/reg"]
    )
    seed = {
        "workspace": "/runs/episodes/e1",
        "runs_root": "/runs",
        "data_dir": "/stage/t",
        "stage_root": "/stage",
        "hide_paths": ["/bank/private", "/reg"],
    }
    env = runner.environment(seed, "/tmp/nooa-relay/x.sock")
    assert "NOOA_CPU_LIST" not in env
    assert runner.environment(seed, "/tmp/nooa-relay/x.sock", "4,5,6")["NOOA_CPU_LIST"] == "4,5,6"
    assert "WANDB_API_KEY" not in env and not any("TOKEN" in name or "SECRET" in name for name in env)
    assert env["NOOA_LLM_SOCKET"] == "/tmp/nooa-relay/x.sock" and env["NOOA_LANDLOCK"] == "1"
    assert (env["NOOA_STAGE_ROOT"], env["NOOA_DATA_ROOT"], env["DATA_DIR"]) == ("/stage", "/stage/t", "/stage/t")
    assert env["NOOA_HIDE_PATHS"] == "/private:/reg:/bank/private" and env["NOOA_SPLIT_QUEUE_DIR"] == "/q"
    assert env["NOOA_SANDBOX_DIR"] == str(SANDBOX_DIR)  # the validator's helpers, from any path
    command = runner.command(seed)
    assert command[:4] == [
        str(SANDBOX_DIR / "isolate_episode.sh"),
        sandbox.python,
        str(SANDBOX_DIR / "worker.py"),
        "--harden",
    ]
    preflight = json.loads(command[command.index("--preflight-args") + 1])
    assert preflight[:2] == ["--require-url", "http://127.0.0.1:8000/v1/models"]
    own = preflight.index("--own-run-root")
    assert preflight[own + 1 : own + 6] == [
        "/runs/episodes/e1",
        "--allow-visible",
        "/stage/t",
        "--allow-visible",
        "/q",
    ]
    deny = preflight[preflight.index("--deny-path") + 1 :]
    assert deny == ["/private", "/reg", "/bank/private", "/proc/1/root", "/proc/1/environ"]
    tail = command[command.index("--") + 1 :]
    for flag, value in [("--max-iterations", "220"), ("--max-tokens", "32768"), ("--time-limit-secs", "12600")]:
        assert tail[tail.index(flag) + 1] == value
    assert "--append-only-history" in tail
    assert tail[tail.index("--cell-timeout") + 1] == "2400" and "--max-command-secs" not in command


def test_command_caps_reach_the_worker_and_set_the_cell_timeout() -> None:
    def command(**limits: float) -> list[str]:
        sandbox = NOOASandboxConfig(python="/opt/nooa/bin/python", preflight=False, **limits)
        runner = SandboxedNOOARunner(sandbox=sandbox, server_client=None, model_server_name="m", max_policy_calls=1)
        return runner.command({"workspace": "/runs/episodes/e1", "runs_root": "/runs"})

    def split(command: list[str]) -> tuple[list[str], dict[str, str]]:
        own, tail = command[: command.index("--")], command[command.index("--") + 1 :]
        return own, {"cell": tail[tail.index("--cell-timeout") + 1]}

    own, tail = split(command(max_shell_secs=1200, max_gpu_secs=3600, max_gpu_queue_secs=1800))
    # Worker options, before "--".
    assert own[own.index("--max-shell-secs") + 1] == "1200.0"
    assert own[own.index("--max-gpu-secs") + 1] == "3600.0" and own[own.index("--max-gpu-queue-secs") + 1] == "1800.0"
    # A cell waiting on a GPU job is never cut: queue 1800 + run 3600 + client grace 20 + 30.
    assert tail["cell"] == "5450.0"
    # Shell cap only: the cell may run the longest shell command plus 30 s.
    own, tail = split(command(max_shell_secs=1200))
    assert "--max-gpu-secs" not in own and tail["cell"] == "1230.0"
    # No caps: cell_timeout_secs, unchanged.
    own, tail = split(command(cell_timeout_secs=100))
    assert "--max-shell-secs" not in own and tail["cell"] == "100.0"


def test_early_finish_refusals_reach_the_worker_only_when_set() -> None:
    def own(**options: int) -> list[str]:
        sandbox = NOOASandboxConfig(python="/opt/nooa/bin/python", preflight=False, **options)
        runner = SandboxedNOOARunner(sandbox=sandbox, server_client=None, model_server_name="m", max_policy_calls=1)
        command = runner.command({"workspace": "/runs/episodes/e1", "runs_root": "/runs"})
        return command[: command.index("--")]

    assert "--early-finish-refusals" not in own()
    flags = own(early_finish_refusals=3)
    assert flags[flags.index("--early-finish-refusals") + 1] == "3"
