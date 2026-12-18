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
"""Cleanup evidence must not depend on worker metadata or parseable harness output."""

import json

import pytest
from fastapi import Request

from nemo_gym.agents import is_harness_termination_failure
from nemo_gym.core import NgFailureEvent
from responses_api_agents.openclaw_agent.tests.test_sandbox import seed, setup  # noqa: F401


async def session(setup):
    agent, sandbox = setup
    body = seed()
    await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    state = agent._session_records[body.agent_session_id].state
    payload = {
        "directory": state.session.session_dir,
        "cwd": state.session.workdir,
        "prompt": "task",
        "config": {},
        "command": [],
        "env": {},
    }
    return state, sandbox, payload


@pytest.mark.parametrize(
    "runtime",
    [
        {},
        {"hostname": "worker", "pid": "123"},
        {"hostname": 1, "pid": 123},
        {"hostname": "worker", "pid": 123, "return_code": 0},
    ],
)
async def test_invalid_runtime_preserves_output_and_confirmed_close(setup, runtime):
    state, sandbox, payload = await session(setup)
    sandbox.runtime_info = runtime
    output = await state.execute(payload, timeout=5, close_timeout=1)
    assert output
    assert state.runtime_info is None
    assert state.session.cleanup == {"cleanup_confirmed": True, "return_code": 0, "error": None, "timed_out": False}
    await state.close(1)
    assert state.session.closed
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize(
    "invalid", [{"cleanup_confirmed": 1}, {"cleanup_confirmed": "true"}, {"cleanup_confirmed": False}]
)
async def test_unconfirmed_receipt_skips_runtime_and_distinguishes_terminal_failure(setup, invalid):
    state, sandbox, payload = await session(setup)
    sandbox.result.update(invalid)
    # A malformed receipt stays a retryable RuntimeError; a negative one is the harness's final typed failure.
    final = invalid["cleanup_confirmed"] is False
    with pytest.raises(NgFailureEvent if final else RuntimeError) as failure:
        await state.execute(payload, timeout=5, close_timeout=1)
    assert is_harness_termination_failure(failure.value) is final
    assert state.session.cleanup is None
    assert state.runtime_info is None
    if invalid["cleanup_confirmed"] is False:
        await state.close(1)
        assert state.session.closed
        assert state.session.termination_error is not None
        assert state.session.capture_error is state.session.termination_error
        assert state.runtime_info is None
        sandbox.disconnect.assert_awaited_once()
        sandbox.stop.assert_not_awaited()
        return
    with pytest.raises(RuntimeError):
        await state.close(1)
    assert not state.session.closed
    sandbox.disconnect.assert_not_awaited()
    sandbox.files[f"{state.session.session_dir}/cleanup.json"] = json.dumps({"cleanup_confirmed": True, "error": None})
    # A stop-before-launch receipt suffices for cleanup, not execution success.
    await state.close(1)
    assert state.session.closed
    assert state.runtime_info is not None


async def test_output_failure_does_not_erase_cleanup_confirmation(setup):
    state, sandbox, payload = await session(setup)
    download = sandbox.download

    async def fail_output(source, destination):
        if source.endswith("/stdout.log") or source.endswith(".jsonl"):
            raise RuntimeError("output unreadable")
        return await download(source, destination)

    sandbox.download = fail_output
    with pytest.raises(RuntimeError, match="returned no valid result"):
        await state.execute(payload, timeout=5, close_timeout=1)
    assert state.session.cleanup["cleanup_confirmed"] is True
    assert state.session.cleanup["error"] is None
    await state.close(1)
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("diagnostics", [{"return_code": "0"}, {"hostname": "extra"}, {"timed_out": 1}])
async def test_diagnostic_schema_drift_does_not_block_capture_or_release(setup, diagnostics):
    state, sandbox, payload = await session(setup)
    sandbox.result.update(diagnostics)
    output = await state.execute(payload, timeout=5, close_timeout=1)
    assert output
    assert state.session.cleanup["cleanup_confirmed"] is True
    if "return_code" in diagnostics:
        assert state.session.cleanup["return_code"] is None
    await state.close(1)
    assert state.session.closed
    sandbox.disconnect.assert_awaited_once()
