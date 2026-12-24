# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import yaml
from minisweagent.config import builtin_config_dir
from minisweagent.models.utils.actions_toolcall_response import BASH_TOOL_RESPONSE_API

from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.miniswe_sandboxed_agent import harness as module
from responses_api_agents.miniswe_sandboxed_agent import timed_environment


MINI_CONFIG = yaml.safe_load((builtin_config_dir / "mini.yaml").read_text())


@pytest.mark.parametrize("observability_enabled", [False, True])
@pytest.mark.parametrize("response_id", ["present", ""])
async def test_real_runner_preserves_model_history_and_tool_observations(
    tmp_path, runner_factory, observability_enabled, response_id
):
    requests = []
    full_output = "start" + "x" * 6000 + "MIDDLE_MUST_BE_ELIDED" + "y" * 6000 + "end"
    # Leave time for the shell and cat to start on loaded CI hosts so the
    # timeout exercises output truncation, not an empty startup observation.
    step_timeout = 10
    commands = ["echo first", "cat large.txt; sleep 60", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]

    async def query(params):
        index = len(requests)
        requests.append(params)
        return NeMoGymResponse.model_validate(
            {
                "id": f"resp_test_{index}" if response_id else "",
                "created_at": 0,
                "object": "response",
                "model": "test",
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
                "output": [
                    {"type": "reasoning", "id": f"rs_{index}", "summary": []},
                    {
                        "type": "function_call",
                        "id": f"fc_{index}",
                        "call_id": f"call_{index}",
                        "name": "bash",
                        "arguments": json.dumps({"command": commands[index]}),
                        "status": "completed",
                    },
                ],
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 3,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 13,
                },
            }
        )

    harness = await runner_factory(
        context=module.HarnessContext(
            session_id="task", instruction="Official task instruction", skills_dir="/skills"
        ),
        config=module.MiniSWEConfig(step_timeout_sec=step_timeout),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[], tool_choice="required"),
        query=query,
        model_name="model",
        directory=tmp_path / "artifacts",
        observability_enabled=observability_enabled,
    )
    Path(harness.context.workdir, "large.txt").write_text(full_output)
    # The runner budget includes startup, separate from the command timeout under test.
    response, termination, extra = await harness.execute(120)
    assert termination.reason == "completed", termination
    assert extra["harness_version"] == "2.4.6"
    assert extra["harness_patches"] == ["command_limit_holds_for_detached_processes"]
    assert len(response.output) == 8
    assert response.usage.total_tokens == 39
    assert response.tool_choice == "required"
    assert (harness.directory / "trajectory.json").is_file()
    for request in requests:
        NeMoGymResponseCreateParamsNonStreaming.model_validate(request)
        assert request["tools"] == [{**BASH_TOOL_RESPONSE_API, "strict": False}]
    assert requests[0]["input"][0]["content"] == MINI_CONFIG["agent"]["system_template"].rstrip("\n")
    prompt = requests[0]["input"][1]["content"]
    assert "Please solve this issue: Official task instruction" in prompt
    assert "Task skills are in /skills" in prompt
    assert platform.system() in prompt
    outcomes = [item for item in response.output if item.type == "function_call_output"]
    assert len(outcomes) == 2  # Native submission exits before saving its tool observation.
    observation = json.loads(outcomes[1].output)
    assert observation["returncode"] == -1
    assert observation["output_head"] == full_output[:5000]
    # Some shells append a killed-process notice to stderr after the timeout.
    assert "end" in observation["output_tail"] and len(observation["output_tail"]) == 5000
    assert f"timed out after {step_timeout} seconds" in observation["exception_info"]
    native = extra["mini_swe_trajectory"]
    assert full_output in next(m for m in native["messages"] if m.get("call_id") == "call_1")["extra"]["raw_output"]
    assert [item["id"] for item in requests[-1]["input"] if item.get("type") == "reasoning"] == ["rs_0", "rs_1"]
    # The host dispatches one runner command, never the model's shell commands.
    assert not any(command in dispatched for command in commands for dispatched in harness.sandbox.commands)
    if observability_enabled:
        records = extra["ng_agent_observations"]["records"]
        assert records[0]["status"] == "completed"
        assert [r["status"] for r in records[1:]] == ["completed", "timeout", "completed"]
        # The submission has no tool output, but its successful command has an exit record with real timing.
        saved = json.loads((harness.directory / "trajectory.json").read_text())
        executions = {
            message.get("call_id") or message["extra"].get("tool_call_id"): message["extra"]
            for message in saved["messages"]
            if message.get("type") == "function_call_output" or message.get("role") == "exit"
        }
        assert set(executions) == {"call_0", "call_1", "call_2"}
        assert executions["call_2"]["exit_status"] == "Submitted"
        for record in records[1:]:
            execution = executions[record["tool_call_id"]]
            for field in ("started_at", "completed_at", "duration_ms"):
                assert record[field] == execution[field]
                assert isinstance(record[field], float)
            assert record["started_at"] <= record["completed_at"]
            assert record["duration_ms"] >= 0
            assert record["timing_source"] == "artifact"
        assert [t["step_count"] for t in extra["ng_trajectory"]["turns"]] == [1, 2, 2]
        assert [gap["code"] for gap in extra["ng_trajectory"]["gaps"]] == (
            [] if response_id else ["model_call_reference_unavailable"] * 3
        )
    else:
        assert "ng_agent_observations" not in extra and "ng_trajectory" not in extra


@pytest.mark.skipif(shutil.which("setsid") is None, reason="needs util-linux setsid")
def test_a_command_limit_holds_when_a_detached_process_keeps_the_output_open(tmp_path, monkeypatch):
    """The command returns at its limit with what it printed, and the process it detached runs to its end."""
    detach = "setsid -f sh -c 'sleep 12; head -c 200000 /dev/zero; echo $? > done' && echo launched"
    shells, popen = [], subprocess.Popen
    monkeypatch.setattr(
        timed_environment.subprocess, "Popen", lambda *a, **k: shells.append(popen(*a, **k)) or shells[-1]
    )
    environment = timed_environment.TimedLocalEnvironment(cwd=str(tmp_path), timeout=1)
    started = time.monotonic()
    output = environment.execute({"command": detach})
    assert time.monotonic() - started < 10
    assert output["extra"]["exception_type"] == "TimeoutExpired" and output["output"] == "launched\n"
    assert not (tmp_path / "done").exists()
    (shell,) = shells
    assert shell.returncode is not None, "the shell is reaped while its detached process still runs"
    deadline = time.monotonic() + 30
    while not (tmp_path / "done").exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert (tmp_path / "done").read_text() == "0\n"


def test_a_command_limit_holds_when_its_process_group_cannot_be_signalled(tmp_path, monkeypatch):
    def refuse(*args):
        raise PermissionError("the command switched user")

    monkeypatch.setattr(timed_environment, "_CLOSE_GRACE_S", 0.1)
    monkeypatch.setattr(timed_environment.os, "killpg", refuse)
    environment = timed_environment.TimedLocalEnvironment(cwd=str(tmp_path), timeout=1)
    started = time.monotonic()
    output = environment.execute({"command": "echo launched; sleep 5"})
    assert time.monotonic() - started < 4
    assert output["extra"]["exception_type"] == "TimeoutExpired" and output["output"] == "launched\n"


def _renamed(command, directory, env, timeout):
    """A private function a later mini-SWE changed."""


@pytest.mark.parametrize("later", [None, _renamed], ids=["removed", "new_signature"])
def test_a_mini_swe_whose_command_function_changed_is_refused(monkeypatch, later):
    monkeypatch.setattr(timed_environment.local, "_run", later)
    with pytest.raises(RuntimeError, match="update timed_environment.py"):
        timed_environment._replace_run()
    assert timed_environment.local._run is later
