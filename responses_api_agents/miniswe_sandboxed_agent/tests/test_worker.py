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

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.miniswe_sandboxed_agent.harness import HarnessContext, MiniSWEConfig


@pytest.mark.parametrize("stop", ["timeout", "cancel", "model_failure", "step_limit", "tool_cancel"])
async def test_runner_stops_before_verification_and_retains_partial_trajectory(tmp_path, runner_factory, stop):
    if stop == "tool_cancel" and sys.platform != "linux":
        pytest.skip("Native descendant cleanup uses Linux /proc")
    entered, exited = asyncio.Event(), asyncio.Event()
    calls = 0

    async def query(params):
        nonlocal calls
        calls += 1
        if calls == 1:
            return NeMoGymResponse(
                id="first",
                created_at=0,
                object="response",
                model="model",
                parallel_tool_calls=False,
                tools=[],
                tool_choice="auto",
                output=[
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "bash",
                        "arguments": json.dumps(
                            {"command": "echo $$ > tool.pid; sleep 60" if stop == "tool_cancel" else "echo inspected"}
                        ),
                        "status": "completed",
                    }
                ],
            )
        entered.set()
        try:
            if stop == "model_failure":
                raise ConnectionError("model unavailable")
            await asyncio.Event().wait()
        finally:
            exited.set()

    harness = await runner_factory(
        context=HarnessContext(session_id="worker-test", instruction="inspect"),
        config=MiniSWEConfig(step_limit=1 if stop == "step_limit" else 0),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        query=query,
        model_name="model",
        directory=tmp_path / "artifacts",
        observability_enabled=True,
    )
    run = asyncio.create_task(harness.execute(20 if stop == "timeout" else 30))
    if stop == "cancel":
        await asyncio.wait_for(entered.wait(), 20)
        run.cancel()
    elif stop == "tool_cancel":
        async with asyncio.timeout(20):
            while not Path(harness.context.workdir, "tool.pid").exists():
                await asyncio.sleep(0.025)
        run.cancel()
    response, outcome, extra = await run
    assert (
        outcome.reason
        == {
            "cancel": "cancelled",
            "timeout": "timeout",
            "model_failure": "infrastructure_error",
            "step_limit": "nonzero_exit",
            "tool_cancel": "cancelled",
        }[stop]
    ), outcome
    assert len(response.output) == (0 if stop == "tool_cancel" else 2)
    if stop == "model_failure":
        assert exited.is_set()
    if stop != "tool_cancel":
        assert extra["mini_swe_trajectory"]["messages"]
        assert (harness.directory / "trajectory.json").exists()
    else:
        assert "mini_swe_trajectory" not in extra
    await asyncio.wait_for(harness.sandbox.runners[0].wait(), 2)
    if stop == "tool_cancel":
        pid = int(Path(harness.context.workdir, "tool.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert len(extra["ng_agent_observations"]["records"]) == 1


async def test_cleanup_transport_failure_keeps_captured_response(tmp_path, runner_factory, monkeypatch):
    async def query(params):
        return NeMoGymResponse(
            id="submitted",
            created_at=0,
            object="response",
            model="model",
            parallel_tool_calls=False,
            tools=[],
            tool_choice="auto",
            output=[
                {
                    "type": "function_call",
                    "call_id": "submit",
                    "name": "bash",
                    "arguments": '{"command":"echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}',
                }
            ],
        )

    harness = await runner_factory(
        context=HarnessContext(session_id="cleanup-test", instruction="submit"),
        config=MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        query=query,
        model_name="model",
        directory=tmp_path / "artifacts",
    )
    close = harness.close

    async def fail_close():
        await close()
        raise ConnectionError("lost cleanup response")

    monkeypatch.setattr(harness, "close", fail_close)
    response, outcome, extra = await harness.execute(30)
    assert outcome.reason == "infrastructure_error"
    assert "lost cleanup response" in outcome.detail
    assert len(response.output) == 1
    assert extra["mini_swe_trajectory"]["info"]["exit_status"] == "Submitted"


async def test_cancellation_during_native_cleanup_retains_trajectory(tmp_path, runner_factory, monkeypatch):
    async def query(params):
        return NeMoGymResponse(
            id="submitted",
            created_at=0,
            object="response",
            model="model",
            parallel_tool_calls=False,
            tools=[],
            tool_choice="auto",
            output=[
                {
                    "type": "function_call",
                    "call_id": "submit",
                    "name": "bash",
                    "arguments": '{"command":"echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}',
                }
            ],
        )

    harness = await runner_factory(
        context=HarnessContext(session_id="cancel-cleanup", instruction="submit"),
        config=MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        query=query,
        model_name="model",
        directory=tmp_path / "artifacts",
    )
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_exec = harness.sandbox.exec

    async def exec_command(command, **kwargs):
        if not command.startswith("setsid"):
            entered.set()
            await release.wait()
            result = await original_exec(command, **kwargs)
            finished.set()
            return result
        return await original_exec(command, **kwargs)

    monkeypatch.setattr(harness.sandbox, "exec", exec_command)
    run = asyncio.create_task(harness.execute(30))
    try:
        await asyncio.wait_for(entered.wait(), 20)
        for _ in range(3):
            run.cancel()
            await asyncio.sleep(0)
            assert not run.done()
            assert not finished.is_set()
    finally:
        release.set()
        response, outcome, extra = await asyncio.wait_for(run, 5)
    assert finished.is_set()
    assert outcome.reason == "cancelled"
    assert len(response.output) == 1
    assert extra["mini_swe_trajectory"]["info"]["exit_status"] == "Submitted"


async def _installed_harness(tmp_path, runner_factory):
    async def query(params):
        raise AssertionError("the model is not queried")

    return await runner_factory(
        context=HarnessContext(session_id="missing-python", instruction="inspect"),
        config=MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        query=query,
        model_name="model",
        directory=tmp_path / "artifacts",
    )


async def test_cleanup_fails_when_the_agent_removed_the_installed_interpreter(tmp_path, runner_factory):
    # After a successful setup a missing interpreter is the agent's doing: its marked descendants can no longer
    # be found, so cleanup must not report success.
    harness = await _installed_harness(tmp_path, runner_factory)
    Path(harness.remote_directory, "venv/bin/python").unlink()
    with pytest.raises(RuntimeError, match="process cleanup failed"):
        await harness.close()


async def test_cleanup_tolerates_a_missing_interpreter_when_setup_never_installed(tmp_path, runner_factory):
    # Setup that stopped before the install has started no process, and must keep its own error.
    harness = await _installed_harness(tmp_path, runner_factory)
    Path(harness.remote_directory, "venv/bin/python").unlink()
    harness._runtime_installed = False
    await harness.close()
