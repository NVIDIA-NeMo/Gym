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
"""Window sessions: one NOOA run across activations, each ending where the window file changed."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from nemo_gym.agents import AGENT_ACTIVATION_HEADER, AgentContinuationRequirements
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.nooa_agent.app import NOOA_WINDOW_KEY, NOOAAgent
from responses_api_agents.nooa_agent.gym_llm import GymModelCall
from responses_api_agents.nooa_agent.sandbox_entrypoint import SandboxInput
from responses_api_agents.nooa_agent.sandbox_runner import SandboxNOOARunner
from responses_api_agents.nooa_agent.tests.test_app import request, seed
from responses_api_agents.nooa_agent.tests.test_config import agent_config, invocation_config
from responses_api_agents.nooa_agent.tests.test_gym_llm import make_llm, model_response
from responses_api_agents.nooa_agent.tests.test_sandbox_runner import artifact, complete_files, payload, runner
from responses_api_agents.nooa_agent.tests.test_sandbox_sessions import access, close
from responses_api_agents.nooa_agent.tests.test_sandbox_sessions import setup as setup  # noqa: F401 - fixture
from responses_api_agents.nooa_agent.window_gate import FileWindowGate, WindowFiles, cut_path, go_path


def call(response_id: str | None) -> GymModelCall:
    model_call = GymModelCall(
        model_ref=ModelServerRef(type="responses_api_models", name="policy"),
        request=NeMoGymResponseCreateParamsNonStreaming(input="task"),
    )
    if response_id is not None:
        model_call.response = NeMoGymResponse.model_validate(model_response(response_id=response_id))
    return model_call


def gate(tmp_path: Path) -> tuple[FileWindowGate, Path, Path]:
    watched = tmp_path / "submission.csv"
    files = WindowFiles(directory=str(tmp_path), watched_file=str(watched))
    return FileWindowGate(files, poll_seconds=0.01), tmp_path, watched


def cut(directory: Path, index: int) -> list[str] | None:
    path = Path(cut_path(str(directory), index))
    return json.loads(path.read_text())["call_ids"] if path.exists() else None


async def release(directory: Path, index: int, held: asyncio.Task) -> None:
    await asyncio.sleep(0.05)
    assert not held.done(), "the policy call must wait for the next activation"
    Path(go_path(str(directory), index)).write_text("")
    await asyncio.wait_for(held, 1)


async def test_the_first_policy_call_ends_activation_1_before_any_call(tmp_path) -> None:
    window_gate, directory, _ = gate(tmp_path)
    held = asyncio.create_task(window_gate.before_call([]))
    await release(directory, 2, held)
    assert cut(directory, 1) == []


async def test_a_changed_file_cuts_with_the_calls_since_the_last_cut(tmp_path) -> None:
    window_gate, directory, watched = gate(tmp_path)
    calls = [call("resp-1")]
    await release(directory, 2, asyncio.create_task(window_gate.before_call([])))

    # Unchanged file: no cut, the call runs at once.
    await asyncio.wait_for(window_gate.before_call(calls), 1)
    calls.append(call("resp-2"))
    watched.write_text("id,label\n1,0\n")
    await release(directory, 3, asyncio.create_task(window_gate.before_call(calls)))
    assert cut(directory, 2) == ["resp-1", "resp-2"]

    # Only the calls after the cut belong to the next one; a failed call has no response id.
    calls += [call(None), call("resp-3")]
    os.utime(watched, ns=(1, 1))
    await release(directory, 4, asyncio.create_task(window_gate.before_call(calls)))
    assert cut(directory, 3) == ["resp-3"]


async def test_a_symlinked_window_file_counts_as_no_file(tmp_path) -> None:
    window_gate, directory, watched = gate(tmp_path)
    await release(directory, 2, asyncio.create_task(window_gate.before_call([])))
    (tmp_path / "elsewhere.csv").write_text("x")
    watched.symlink_to(tmp_path / "elsewhere.csv")
    await asyncio.wait_for(window_gate.before_call([call("resp-1")]), 1)
    assert cut(directory, 2) is None


async def test_the_gate_runs_before_the_call_is_charged_or_sent() -> None:
    llm, client, state = make_llm(model_response(response_id="resp-9"))
    seen: list[tuple[int, int]] = []

    async def before_call(calls) -> None:
        seen.append((len(calls), state.used))

    llm._before_call = before_call
    await llm.acall([{"role": "user", "content": "hi"}])
    await llm.acall([{"role": "user", "content": "hi"}])
    assert seen == [(0, 0), (1, 1)]
    assert client.post.await_count == 2


@pytest.mark.parametrize("window_file", ["/etc/passwd", "../outside.csv", "submission/../../x", "/"])
def test_window_file_must_be_relative(window_file: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        agent_config(window_file=window_file)


def window_request(index: int) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "headers": [(AGENT_ACTIVATION_HEADER.encode(), str(index).encode())],
            "path": "/ng-rollout/rollout-a2/v1/responses",
            "path_params": {"rollout_id": "rollout-a2"},
            "session": {"agent_session_id": "session"},
        }
    )


@pytest.fixture
def window_agent(setup, monkeypatch):  # noqa: F811 - the imported fixture
    instance, sandbox, _, _ = setup
    instance.config.window_file = "submission/submission.csv"
    runs: list[asyncio.Event] = []

    async def run(runner: SandboxNOOARunner, request) -> object:
        # The worker: cut activation 1 at once, cut activation 2 after one call, then finish.
        sandbox.files[cut_path(runner.window.directory, 1)] = json.dumps({"call_ids": []})
        while go_path(runner.window.directory, 2) not in sandbox.files:
            await asyncio.sleep(0.01)
        sandbox.files[cut_path(runner.window.directory, 2)] = json.dumps({"call_ids": ["resp-1"]})
        while go_path(runner.window.directory, 3) not in sandbox.files:
            await asyncio.sleep(0.01)
        finished = asyncio.Event()
        runs.append(finished)
        await finished.wait()
        return artifact().run_result()

    monkeypatch.setattr(SandboxNOOARunner, "run", run)
    monkeypatch.setattr("responses_api_agents.nooa_agent.sandbox_runner.WINDOW_POLL_SECONDS", 0.01)
    return instance, sandbox, runs


async def open_window_session(instance: NOOAAgent) -> None:
    await instance.seed_agent_session(
        request(),
        seed(sandbox_access=access(), continuation=AgentContinuationRequirements(observations=[])),
    )


async def activate(instance: NOOAAgent, index: int, text: str = "task") -> NeMoGymResponse:
    return await instance.responses(window_request(index), NeMoGymResponseCreateParamsNonStreaming(input=text))


async def test_each_activation_ends_at_a_cut_and_a_replay_returns_the_same_reply(window_agent) -> None:
    instance, sandbox, runs = window_agent
    await open_window_session(instance)
    state = instance._require_agent_session("session")
    assert state.runner.window.watched_file == "/app/submission/submission.csv"

    first = await activate(instance, 1)
    assert getattr(first, NOOA_WINDOW_KEY) == {"end": "cut", "call_ids": []}
    second = await activate(instance, 2)
    assert getattr(second, NOOA_WINDOW_KEY) == {"end": "cut", "call_ids": ["resp-1"]}
    assert second.id == "resp-1"
    # A retried activation gets the reply it already got, without releasing the worker again.
    assert await activate(instance, 2) == second
    assert go_path(state.runner.window.directory, 3) not in sandbox.files

    third = asyncio.create_task(activate(instance, 3))
    while not runs:
        await asyncio.sleep(0.01)
    runs[0].set()
    final = await asyncio.wait_for(third, 1)
    assert getattr(final, NOOA_WINDOW_KEY) == {"end": "finished"}
    assert final.id == artifact().response.id
    complete_files(state.runner, sandbox)
    await close(instance)


async def test_an_activation_must_repeat_the_first_request(window_agent) -> None:
    instance, _, _ = window_agent
    await open_window_session(instance)
    await activate(instance, 1)
    with pytest.raises(HTTPException, match="repeats the first"):
        await activate(instance, 2, text="other")


async def test_close_stops_a_held_episode(window_agent) -> None:
    instance, sandbox, _ = window_agent
    await open_window_session(instance)
    await activate(instance, 1)
    await asyncio.wait_for(activate(instance, 2), 1)
    state = instance._require_agent_session("session")
    pending = asyncio.create_task(activate(instance, 3))
    await asyncio.sleep(0.05)
    complete_files(state.runner, sandbox)
    await close(instance)
    assert state.execution.cancelled()
    # The activation still waiting for its cut ends with the session.
    with pytest.raises(asyncio.CancelledError):
        await pending


async def test_window_sessions_need_sandboxed_mode_and_a_window_file(setup, monkeypatch) -> None:  # noqa: F811
    instance, _, _, _ = setup
    continuation = AgentContinuationRequirements(observations=[])
    with pytest.raises(HTTPException, match="multi-turn continuation"):
        await instance.seed_agent_session(request(), seed(sandbox_access=access(), continuation=continuation))

    embedded = NOOAAgent(
        config=agent_config(nooa=invocation_config(), window_file="submission/submission.csv"),
        server_client=instance.server_client,
    )
    with pytest.raises(HTTPException, match="execution_mode: sandboxed"):
        await embedded.seed_agent_session(request(), seed(continuation=continuation))


async def test_the_worker_input_names_the_gate_files() -> None:
    window_runner, sandbox = runner()
    window_runner.window = WindowFiles(directory=f"{window_runner.directory}/windows", watched_file="/app/out.csv")
    await window_runner.prepare()
    assert f"{window_runner.directory}/windows" in sandbox.exec.await_args.args[0]
    await window_runner._stage_activation(payload().request)
    staged = SandboxInput.model_validate_json(sandbox.files[f"{window_runner.directory}/input.json"])
    assert staged.window == window_runner.window
