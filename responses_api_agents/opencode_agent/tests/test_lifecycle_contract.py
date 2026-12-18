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

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import Request

from nemo_gym.agents import is_harness_termination_failure
from nemo_gym.core import NgFailureEvent
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import seed, setup  # noqa: F401


async def session(setup):
    agent, sandbox = setup
    body = seed()
    await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    state = agent._session_records[body.agent_session_id].state
    private = ("HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME")
    payload = {
        "cwd": state.session.workdir,
        "prompt": "task",
        "command": [],
        "env": {key: f"{state.session.session_dir}/{key}" for key in private},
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
    execute = sandbox.exec.side_effect

    async def fail_output(command, **kwargs):
        if "opencode.db-wal" in command:
            assert state.session.cleanup["cleanup_confirmed"] is True
            return SimpleNamespace(return_code=1, error_type=None, stderr="database unreadable")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = fail_output
    with pytest.raises(RuntimeError, match="transcript capture failed"):
        await state.execute(payload, timeout=5, close_timeout=1)
    assert state.session.cleanup["cleanup_confirmed"] is True
    assert state.session.cleanup["error"] is None
    await state.close(1)
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("capture_fails", [False, True])
async def test_cancel_captures_partial_output_only_after_cleanup_and_keeps_original_error(setup, capture_fails):
    state, sandbox, payload = await session(setup)
    sandbox.blocked = True
    execute = sandbox.exec.side_effect
    snapshots = []

    async def capture(command, **kwargs):
        if "opencode.db-wal" in command:
            assert state.session.cleanup["cleanup_confirmed"] is True
            snapshots.append(command)
            if capture_fails:
                raise RuntimeError("snapshot unavailable")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = capture
    state.task = asyncio.create_task(state.execute(payload, timeout=5, close_timeout=1))
    await asyncio.wait_for(sandbox.started.wait(), 2)
    state.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await state.task
    assert len(snapshots) == 1
    assert state.session.cleanup["error"] is None
    await state.close(1)
    assert state.session.closed
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize(
    "receipt", [None, {"cleanup_confirmed": False, "return_code": 0, "error": None, "timed_out": False}]
)
async def test_snapshot_requires_positive_cleanup_before_any_io(setup, tmp_path, receipt):
    state, sandbox, _ = await session(setup)
    state.session.cleanup = receipt
    sandbox.exec.reset_mock()
    with pytest.raises(RuntimeError, match="requires confirmed cleanup"):
        await state.snapshot(tmp_path, 1)
    sandbox.exec.assert_not_awaited()
    await state.close(1)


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
