# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.miniswe_sandboxed_agent.harness import HarnessContext, MiniSWEConfig
from responses_api_agents.miniswe_sandboxed_agent.timed_environment import CheckpointedAgent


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
    run = asyncio.create_task(harness.execute(10 if stop == "timeout" else 15))
    if stop == "cancel":
        await asyncio.wait_for(entered.wait(), 10)
        run.cancel()
    elif stop == "tool_cancel":
        async with asyncio.timeout(10):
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
    assert len(response.output) == (1 if stop == "tool_cancel" else 2)
    if stop == "model_failure":
        assert exited.is_set()
    assert extra["mini_swe_trajectory"]["messages"]
    assert (harness.directory / "trajectory.json").exists()
    await asyncio.wait_for(harness.sandbox.runners[0].wait(), 2)
    if stop == "tool_cancel":
        pid = int(Path(harness.context.workdir, "tool.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        tools = [record for record in extra["ng_agent_observations"]["records"] if record["kind"] == "tool_call"]
        assert len(tools) == 1
        assert tools[0]["status"] == "cancelled"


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
    response, outcome, extra = await harness.execute(15)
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
    run = asyncio.create_task(harness.execute(15))
    try:
        await asyncio.wait_for(entered.wait(), 10)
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


@pytest.mark.parametrize("signal", ["TERM", "KILL"])
@pytest.mark.parametrize("completed_tool", [False, True])
async def test_command_killing_agent_keeps_response_and_completed_observations(
    tmp_path, runner_factory, signal, completed_tool
):
    commands = (["printf 'completed observation'"] if completed_tool else []) + [f'kill -{signal} "$PPID"']

    async def query(params):
        return NeMoGymResponse(
            id="last-response",
            created_at=0,
            object="response",
            model="model",
            parallel_tool_calls=True,
            tools=[],
            tool_choice="auto",
            output=[
                {
                    "type": "function_call",
                    "call_id": f"call_{index}",
                    "name": "bash",
                    "arguments": json.dumps({"command": command}),
                }
                for index, command in enumerate(commands)
            ],
            usage={
                "input_tokens": 17,
                "output_tokens": 9,
                "total_tokens": 26,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        )

    harness = await runner_factory(
        context=HarnessContext(session_id="self-kill", instruction="inspect"),
        config=MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        query=query,
        model_name="model",
        directory=tmp_path / "artifacts",
        observability_enabled=True,
    )
    response, outcome, extra = await harness.execute(15)
    assert outcome.reason == "killed", outcome
    assert response.usage.input_tokens == 17
    assert response.usage.output_tokens == 9
    trajectory = extra["mini_swe_trajectory"]
    assert trajectory["info"]["model_stats"]["api_calls"] == 1
    assert trajectory["info"]["exit_status"] == ""
    outputs = [item for item in response.output if item.type == "function_call_output"]
    assert len(outputs) == int(completed_tool)
    if completed_tool:
        assert outputs[0].call_id == "call_0"
        assert "completed observation" in outputs[0].output
    tools = [item for item in extra["ng_agent_observations"]["records"] if item["kind"] == "tool_call"]
    assert [tool["status"] for tool in tools] == (["completed"] if completed_tool else []) + ["incomplete"]


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_interrupted_checkpoint_preserves_previous_complete_trajectory(tmp_path, monkeypatch, failure):
    agent = CheckpointedAgent(
        model=SimpleNamespace(serialize=lambda: {}),
        env=SimpleNamespace(serialize=lambda: {}),
        system_template="",
        instance_template="",
    )
    path = tmp_path / "trajectory.json"
    agent.messages = [{"role": "assistant", "content": "previous response"}]
    agent.save(path)
    previous = json.loads(path.read_text())
    agent.messages.append({"role": "tool", "content": "completed observation"})

    def partial_write(data, handle, **kwargs):
        handle.write('{"info":')
        raise OSError("interrupted checkpoint write")

    def failed_replace(source, target):
        raise OSError("interrupted checkpoint replace")

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(json, "dump", partial_write)
        else:
            patch.setattr(Path, "replace", failed_replace)
        with pytest.raises(OSError, match="interrupted checkpoint"):
            agent.save(path)
    assert json.loads(path.read_text()) == previous
    current = agent.save(path)
    assert json.loads(path.read_text()) == current
    assert current["messages"][-1]["content"] == "completed observation"
